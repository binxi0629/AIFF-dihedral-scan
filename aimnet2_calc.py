#!/usr/bin/env python
# coding=utf-8
"""
Author: xibin binxi_@outlook.com
Date: 2026-01-17 15:41:32
LastEditors: xibin binxi_@outlook.com
LastEditTime: 2026-01-17 15:41:32
Description:

Copyright (c) 2026 by StoneWise, All Rights Reserved.
"""

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem
import ase.calculators.calculator


class AIMNet2RdkitCalc:
    implemented_properties = ["energy", "forces", "free_energy", "charges"]

    def __init__(self, model, chage=None):
        self.model = model
        self.device = next(model.parameters()).device
        cutoff = max(v.item() for k, v in model.state_dict().items() if k.endswith("aev.rc_s"))
        self.cutoff = float(cutoff)

    def _make_input(self, mol, charge=None):
        # 检查mol是否具有构象
        if mol.GetNumConformers() == 0:
            raise ValueError("No conformer found!")

        conf = mol.GetConformer()
        positions = []
        atomic_numbers = []
        for atom in mol.GetAtoms():
            pos = conf.GetAtomPosition(atom.GetIdx())
            positions.append([pos.x, pos.y, pos.z])
            atomic_numbers.append(atom.GetAtomicNum())

        coord = torch.as_tensor(positions, dtype=torch.float, device=self.device).unsqueeze(0)  # [1, N, 3]
        t_numbers = torch.as_tensor(atomic_numbers, dtype=torch.long, device=self.device).unsqueeze(0)
        if charge is None:
            charge = Chem.GetFormalCharge(mol)
        t_charge = torch.tensor([charge], dtype=torch.float, device=self.device)

        d = dict(coord=coord, numbers=t_numbers, charge=t_charge)
        return d

    def _eval_model(self, d, forces=True):
        prev = torch.is_grad_enabled()
        torch._C._set_grad_enabled(forces)
        if forces:
            d["coord"].requires_grad_(True)
        _out = self.model(d)
        ret = dict(energy=_out["energy"].item(), charges=_out["charges"].detach()[0].cpu().numpy())
        if forces:
            if "forces" in _out:
                f = _out["forces"][0]
            else:
                f = -torch.autograd.grad(_out["energy"], d["coord"])[0][0]
            ret["forces"] = f.detach().cpu().numpy()
        torch._C._set_grad_enabled(prev)
        return ret

    def calculate(self, mol=None, properties=["energy"]):
        _in = self._make_input(mol)
        do_forces = "forces" in properties
        ret = self._eval_model(_in, do_forces)

        return ret


class AIMNet2AseCal(ase.calculators.calculator.Calculator):
    """ ASE calculator for AIMNet2 model
    Arguments:
        model (:class:`torch.nn.Module`): AIMNet2 model
        charge (int or float): molecular charge.  Default: 0
    """

    implemented_properties = ['energy', 'forces', 'free_energy', 'charges']

    def __init__(self, model, charge=0):
        super().__init__()
        self.model = model
        self.charge = charge
        self.device = next(model.parameters()).device
        cutoff = max(v.item() for k, v in model.state_dict().items() if k.endswith('aev.rc_s'))
        self.cutoff = float(cutoff)
        self._t_numbers = None
        self._t_charge = None

    def do_reset(self):
        self._t_numbers = None
        self._t_charge = None
        self.charge = 0.0

    def set_charge(self, charge):
        self.charge = float(charge)

    def _make_input(self):
        coord = torch.as_tensor(self.atoms.positions).to(torch.float).to(self.device).unsqueeze(0)
        if self._t_numbers is None:
            self._t_numbers = torch.as_tensor(self.atoms.numbers).to(torch.long).to(self.device).unsqueeze(0)
            self._t_charge = torch.tensor([self.charge], dtype=torch.float, device=self.device)
        d = dict(coord=coord, numbers=self._t_numbers, charge=self._t_charge)
        return d

    def _eval_model(self, d, forces=True):
        prev = torch.is_grad_enabled()
        torch._C._set_grad_enabled(forces)
        if forces:
            d['coord'].requires_grad_(True)
        _out = self.model(d)
        ret = dict(energy=_out['energy'].item(), charges=_out['charges'].detach()[0].cpu().numpy())
        if forces:
            if 'forces' in _out:
                f = _out['forces'][0]
            else:
                f = - torch.autograd.grad(_out['energy'], d['coord'])[0][0]
            ret['forces'] = f.detach().cpu().numpy()
        torch._C._set_grad_enabled(prev)
        return ret

    def calculate(self, atoms=None, properties=['energy'],
                  system_changes=ase.calculators.calculator.all_changes):
        super().calculate(atoms, properties, system_changes)
        _in = self._make_input()
        do_forces = 'forces' in properties
        _out =  self._eval_model(_in, do_forces)

        self.results['energy'] = _out['energy']
        self.results['charges'] = _out['charges']
        if do_forces:
            self.results['forces'] = _out['forces']
