# Changelog

## 0.3.0 (2026-12-23)

### Added
- **Gaussian and Q-Chem.** `fukuimap gaussian *.log` and `fukuimap qchem *.out` read the N, N+1
  and N−1 single points like the ORCA route does, and `fukuimap gaussian-inputs` /
  `fukuimap qchem-inputs` write the three jobs plus a run script. Charges: Hirshfeld, CM5,
  Mulliken, CHELPG and Merz-Kollman. The web app accepts outputs from all three programs.
  Python: `fm.from_outputs(*files)` detects the program.
- **Geometry check that survives reorientation.** Gaussian and Q-Chem rotate the molecule
  differently in each job, so geometries are superimposed (Kabsch) before the vertical check.
- **CREST conformer ensembles.** `--crest` replaces the RDKit conformers with a CREST search
  (GFN2, or GFN-FF followed by GFN2 re-optimisation), for the xTB and the DFT engines.
- **Conformer averaging for the DFT engine.** `fukuimap dft "SMILES" --ensemble N` runs the DFT
  single points on each conformer and Boltzmann-weights them by the DFT energies.
- **Experimental charge + frontier score** (`--charge-frontier LAMBDA`,
  `FukuiResult.charge_frontier(lam)`), with its benchmark in `benchmark/charge_frontier/`.
- A CI job that installs CREST from conda-forge, so the CREST tests run on every push.

### Tested and not adopted
- Adding a charge term to the Fukui index (f⁻ − λq, f⁺ + λq) to fix the meta-director and SNAr
  misses. With λ chosen by cross-validation on RegioSQM20 it gains 0.4 points (McNemar p = 0.50),
  and no λ fixes those cases on the textbook set. It stays an experimental option, not the
  default. Details: [benchmark/charge_frontier/RESULTS.md](benchmark/charge_frontier/RESULTS.md).

### Checks
- Same molecule and level from ORCA, Gaussian and Q-Chem: f⁻ agrees within 0.0004 e (Mulliken,
  ORCA vs Gaussian) and 0.0036 e (Hirshfeld, ORCA vs Q-Chem).
- 84 tests (was 52), on Python 3.10 to 3.13.

### Changed
- README compares FukuiMap with Multiwfn and ChemTools, and links live demo reports.
- Roadmap: JOSS paper removed; PyPI release listed on its own.

## 0.2.0 (2026-11-29)

First public release: GFN-xTB engine with conformer averaging and batch mode, free DFT engine
(PySCF, Hirshfeld charges, isosurfaces), ORCA inputs and outputs, interactive HTML report,
Streamlit app, Docker image, and the textbook and RegioSQM20 benchmarks.
