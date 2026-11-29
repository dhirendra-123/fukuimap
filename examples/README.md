# Examples

* `slurm_orca.sh`: SLURM template for an ORCA job folder written by `fukuimap orca-inputs`.
* `molecules.csv`: input for batch mode: `fukuimap batch examples/molecules.csv -o results.csv --sites sites.csv`.
* `demo/`: interactive reports (open in any browser; no internet needed):
  * `indole_xtb.html`: fast engine, f⁻ surface map
  * `cyclohexenone_dft.html`: PySCF DFT engine with real-space Fukui isosurfaces and Parr functions
  * `divinylbenzene_orca.html`: built from real ORCA 6 outputs (B3LYP/STO-3G, cclib test files)
