#!/usr/bin/env python
# coding=utf-8
import logging
import warnings
from copy import deepcopy, copy
import numpy as np
import re
import os
import argparse
from time import time
import torch

from ase.io import write
from io import StringIO

import ase
from ase.optimize import LBFGS
from ase.units import kB
from ase.io.trajectory import Trajectory # https://wiki.fysik.dtu.dk/ase/ase/io/trajectory.html#trajectory
from ase.calculators.dftd3 import DFTD3
from ase.constraints import FixAtoms
from ase.optimize.basin import BasinHopping
from openbabel import pybel
from rdkit import Chem
from rdkit.Chem.rdmolfiles import (
    MolFromMol2File,
    MolFromMolBlock,
    MolFromMolFile,
    MolFromPDBFile,
    MolFromSmiles,
    SDMolSupplier,
)

warnings.filterwarnings(action="ignore")
logger = logging.getLogger(__name__)
# log settings
formatter = logging.Formatter(fmt="%(asctime)s - %(levelname)s - %(message)s", datefmt="%m/%d/%Y %H:%M:%S")
stream_handler = logging.StreamHandler()
stream_handler.setFormatter(formatter)
logger.setLevel("INFO")
logger.addHandler(stream_handler)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
    
    
class AIMnet2Optimizer:
    def __init__(
        self, 
        mlff_model=None,
        functional="b973c",
        aimnet2_root="./aimnet2_models/",
        opt=False,
    ):
        # 准备机器学习力场模型，默认使用AIMnet2
        if mlff_model is None:
            assert aimnet2_root is not None, "AIMnet2 model root is not passed correctly."
            mlff_model = self._load_aimnet2_model(
                aimnet2_root_path=aimnet2_root, 
                functional=functional
            )
        self.mlff_model = mlff_model
        # 准备AIMnet2算子
        from aimnet2_calc import AIMNet2AseCal as Aimnet2Calc
        # if opt:
        #     from aimnet2_calc import AIMNet2AseCal as Aimnet2Calc 
        # else:
        #     from aimnet2_calc import AIMNet2RdkitCalc as Aimnet2Calc
        self.calc = Aimnet2Calc(mlff_model)
            
    def _load_aimnet2_model(
        self,
        functional="b973c",
        aimnet2_root_path="./aimnet2_models/",
        device=None,
    ):
        model_path = "aimnet2_b973c_ens.jpt" if functional == "b973c" else "aimnet2_wb97m-d3_ens.jpt"
        model_path = os.path.join(aimnet2_root_path, model_path)
        if device is None:
            device = torch.device(f"cuda" if torch.cuda.is_available() else "cpu")
        mlff_model = torch.jit.load(model_path, map_location=device)
        logger.info(f"Sucessfully loaded AIMnet2 model from {aimnet2_root_path} using the functional {functional}.")
        return mlff_model

    def prepare_mols(self, ligand_mols, pocket_pdb_path=None, add_Hs=False):
        self.ligand_atoms_list = []
        self.complex_atoms_list = []
        self.pocket_indices_list = []
        self.charge_list = []
        valid_cnt = 0
        if pocket_pdb_path is not None:
            pocket_mol = Chem.MolFromPDBFile(pocket_pdb_path, removeHs=False)
            assert pocket_mol is not None, "Pocket is not passed correctly."
            logger.info(f"Successfully loaded pocket from {pocket_pdb_path}")
            for _, mol in enumerate(ligand_mols):
                try:
                    if add_Hs:
                        mol = Chem.AddHs(mol, addCoords=True)
                    charge=Chem.GetFormalCharge(mol)
                    complex_mol, _, protein_indices = self._prepare_single_complex(mol, pocket_mol)
                    lig_atoms = self.rdkit_mol_to_atoms(mol)
                    complex_atoms = self.rdkit_mol_to_atoms(complex_mol)
                    assert complex_atoms is not None, "Complex mol is None!"
                    valid_cnt+=1
                except Exception as e:
                    logger.error(e)
                    mol = None
                    charge = 0
                    complex_mol = None
                    protein_indices = []
                    continue
                self.ligand_atoms_list.append(lig_atoms)
                self.charge_list.append(charge)
                self.complex_atoms_list.append(complex_atoms)
                self.pocket_indices_list.append(protein_indices)
            logger.info(f"Loaded {valid_cnt}/{len(ligand_mols)} complexes.")
        else:
            for _, mol in enumerate(ligand_mols):
                if add_Hs:
                    mol = Chem.AddHs(mol, addCoords=True)
                charge=0
                lig_atoms=None
                if mol is not None:
                    charge=Chem.GetFormalCharge(mol)
                    lig_atoms = self.rdkit_mol_to_atoms(mol)
                    valid_cnt +=1
                self.charge_list.append(charge)
                self.ligand_atoms_list.append(lig_atoms)
            logger.info(f"Loaded {valid_cnt}/{len(ligand_mols)} molecules.")

    def run(
        self,
        ligand_mols,
        pocket_pdb_path=None,
        fix_pocket=False,
        fmax=5e-3,
        steps=1000,
        verbose=False,
        save_to_dir=None,
        add_Hs=False,
    ):  
        self.prepare_mols(ligand_mols, pocket_pdb_path, add_Hs=add_Hs)
        self.potential_energy_list = []
        if pocket_pdb_path is not None:
            # 配体-蛋白口袋复合物优化
            for i, atoms in enumerate(self.complex_atoms_list):
                start_time = time()
                charge = self.charge_list[i]

                self.calc.do_reset()
                self.calc.set_charge(charge)
                if fix_pocket:
                    c = FixAtoms(indices=self.pocket_indices_list[i])
                    atoms.set_constraint(c)
                atoms.set_calculator(self.calc)
                # 结构优化
                self._optimize(atoms, prec=fmax, steps=steps, verbose=verbose)
                mol = self.ase_atoms_to_pybel_mol(atoms)
                this_energy = self.ev_to_kcal_per_mol(atoms.get_potential_energy())
                self.potential_energy_list.append(this_energy)
                end_time = time()
                logger.info(
                    f"No.{i+1} Complex | ligand charge: {charge} | Energy (kcal/mol): {this_energy:8.2f} | time cost {end_time-start_time:.4f}s"
                )
                if save_to_dir is not None:
                    out_file = os.path.join(save_to_dir, f"optimized_complex{i+1}.pdb")
                    with open(out_file, 'w') as f:
                        # 将ENERGY和RELATIVE_ENERGY存入
                        mol.data["Energy (kcal/mol)"] =  this_energy
                        f.write(mol.write(re.split('\.', out_file)[-1]))
                        logger.info(f"Saved optimized structure to {out_file}")
                
        else:
            # 小分子优化 
            for i, atoms in enumerate(self.ligand_atoms_list):
                # 配体-蛋白口袋复合物优化
                start_time = time()
                charge = self.charge_list[i]

                self.calc.do_reset()
                self.calc.set_charge(charge)
                atoms.set_calculator(self.calc)
                # 结构优化
                self._optimize(atoms, prec=fmax, steps=steps, verbose=verbose)
                mol = self.ase_atoms_to_pybel_mol(atoms)
                this_energy = self.ev_to_kcal_per_mol(atoms.get_potential_energy())
                self.potential_energy_list.append(this_energy)
                end_time = time()
                logger.info(
                    f"No.{i+1} Molecules | ligand charge: {charge} | Energy (kcal/mol): {this_energy:8.2f} | time cost {start_time-end_time:.4f}s"
                )
                if save_to_dir is not None:
                    out_file = os.path.join(save_to_dir, f"optimized_molecule{i+1}.sdf")
                    with open(out_file, 'w') as f:
                        # 将ENERGY和RELATIVE_ENERGY存入
                        mol.data["Energy (kcal/mol)"] =  this_energy
                        f.write(mol.write(re.split('\.', out_file)[-1]))
                        logger.info(f"Saved optimized structure to {out_file}") 
        
    # 将输入蛋白口袋和配体分子拼成复合物
    def _prepare_single_complex(self, ligand_mol, protein_mol):
        try:
            cur_complex = Chem.CombineMols(ligand_mol, protein_mol)
            lig_indices = list(range(ligand_mol.GetNumAtoms()))
            protein_indices = list(
                range(ligand_mol.GetNumAtoms(), protein_mol.GetNumAtoms() + ligand_mol.GetNumAtoms())
            )
        except Exception as e:
            logger.error(e)
            cur_complex = None
            lig_indices = []
            protein_indices = []
        return cur_complex, lig_indices, protein_indices

    def _optimize(self, atoms, prec=1e-3, steps=1000, traj=None, verbose=False):
        with torch.jit.optimized_execution(False):
            if verbose:
                # opt = BasinHopping(atoms,
                #                 trajectory=traj,
                #                 dr=0.2,
                #                 temperature=400*kB,
                #                 fmax=0.3,
                #                 optimizer_logfile='opt_log'
                #                 )
                # opt.run(steps)

                opt = LBFGS(atoms, trajectory=traj)
            else:
                opt = LBFGS(atoms, logfile=None, trajectory=traj)
            opt.run(prec, steps)

    def ase_atoms_to_pybel_mol(self, atoms, addh=False):
        # 1. 先把ASE Atoms转成xyz字符串
        s = StringIO()
        write(s, atoms, format='xyz')
        xyz_str = s.getvalue()
        # 2. 用pybel读取xyz字符串
        mol = pybel.readstring("xyz", xyz_str)
        # 可选：自动补氢（很多时候需要）
        if addh:
            mol.addh()
            
        return mol

    # 更新优化后的原子
    def update_mol(self, mol, atoms, align=True):
        # make copy
        mol_old = pybel.Molecule(pybel.ob.OBMol(mol.OBMol))
        # update coord
        for i, c in enumerate(atoms.get_positions()):
            mol.OBMol.GetAtom(i+1).SetVector(*c.tolist())
        # align
        if align:
            aligner = pybel.ob.OBAlign(False, False)
            aligner.SetRefMol(mol_old.OBMol)
            aligner.SetTargetMol(mol.OBMol)
            aligner.Align()
            rmsd = aligner.GetRMSD()
            aligner.UpdateCoords(mol.OBMol)
            print(f'RMSD: {rmsd:.2f} Angs')
        
    # 将pybel对象转换为ase Atom对象
    def pybel_to_atoms(self, pybel_mol) -> ase.Atoms:
        coord = np.array([a.coords for a in pybel_mol.atoms])
        numbers = np.array([a.atomicnum for a in pybel_mol.atoms])
        atoms = ase.Atoms(positions=coord, numbers=numbers)
        return atoms

    # 将rdkit mol对象转换为ase Atom对象
    def rdkit_mol_to_atoms(self, mol) -> ase.Atoms:
        # 获取构象
        conf = mol.GetConformer(-1)
        # 原子符号 & 坐标
        symbols = []
        positions = []
        for atom in mol.GetAtoms():
            symbol = atom.GetSymbol()
            pos = conf.GetAtomPosition(atom.GetIdx())
            symbols.append(symbol)
            positions.append([pos.x, pos.y, pos.z])
        positions = np.array(positions)
        # 创建 ASE Atoms 对象
        atoms = ase.Atoms(
            symbols=symbols,
            positions=positions,
            pbc=False                  # 分子通常不周期性
        )
        return atoms
    
    # 能量单位转换
    def ev_to_hartree(self, energy):
        return energy/27.211396641308  

    def ev_to_kcal_per_mol(self, energy):
        return energy * 23.0621

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--molecule_path', type=str, default=None, help="Path of molecules to be loaded.")
    parser.add_argument('--pocket_pdb_path', type=str, default=None, help="Path of pocket PDB to be loaded.")
    parser.add_argument('--fmax', type=float, default=5e-3, help="Optimization threshold. Default: 5e-3.")
    parser.add_argument('--functional', type=str, default='b973c', help="Choose functional that the model is trained on. Options: b973c (default) and wb97m-d3")
    parser.add_argument('--save_to_dir', type=str, default=None, help="Save the optimized configurations into the diretcory.")
    parser.add_argument('--verbose', action='store_true', help="Switch to show optimization info.")
    parser.add_argument('--steps', type=int, default=1000, help="Optimization steps.")
    parser.add_argument('--opt', action='store_true', help="Run geometry optimization calculation.")
    parser.add_argument('--add_Hs', action='store_true', help="Whether to add hydrogens for input molecules using rdkit.")
    parser.add_argument('--fix_pocket', action='store_true', help="Fix protein pocket during ligand minimization.")
    args = parser.parse_args()
       
    ligand_mols = [mol for mol in Chem.SDMolSupplier(args.molecule_path, removeHs=False)]
    optimizer = AIMnet2Optimizer(
        opt=args.opt
    )
    optimizer.run(
        ligand_mols,
        pocket_pdb_path=args.pocket_pdb_path,
        fix_pocket=args.fix_pocket,
        fmax=args.fmax,
        steps=args.steps,
        verbose=args.verbose,
        save_to_dir=args.save_to_dir,
        add_Hs=args.add_Hs,
    )
    

if __name__ == '__main__':
    main()