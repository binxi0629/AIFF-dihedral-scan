# MLFF_geometry_optimization

使用机器学习力场（AIMNet2）模型进行几何优化

如对AIMnet2感兴趣， 可以参见官方github [repo](https://github.com/isayevlab/AIMNet2).

现基于AIMNet2支持以下场景：

1. 输入小分子SDF进行分子构象几何优化
2. 输入小分子SDF进行构象单点能计算
3. 输入配体分子SDF以及结合口袋PDB文件，进行构象几何优化
4. 输入配体分子SDF以及结合口袋PDB文件，进行固定口袋原子的几何优化

## 参数说明
```
--molecule_path         # 输入分子SDF路径
--pocket_pdb_path       # 可选，配体结合蛋白口袋路径、通常取配体分子周围6\AA作为口袋以节省计算开销
--opt                   # 是否进行优化（或仅执行单点能计算）
--fix_pocket            # 是否固定口袋、仅优化小分子
--fmax                  # 力收敛标准，默认 5e-3
--functional            # 泛函数选择，b973c (default) and wb97m-d3
--save_to_dir           # 存放优化后的构象
--steps                 # 最大优化迭代步长
--add_Hs                # 是否对小分子进行加氢（调用rdkit）
```
## Example
```bash
python mlff_geometry_opt.py --molecule_path xxxx.sdf --pocket_pdb_path xxxx.pdb --opt --fix_pocket --save_to_dir results/
```
## Authors and acknowledgment
Feel free to contact Bin XI if you have any question or suggestion.

Email: bxi@bjmu.edu.cn or binxi_@outlook.com 

## License
MIT license.
