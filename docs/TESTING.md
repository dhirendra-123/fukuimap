# How to test FukuiMap yourself

FukuiMap's claims are meant to be checked, not trusted. This guide goes from a two-minute
smoke test to validating it against your own ORCA calculations. Each step lists the command
and the result you should see.

---

## Level 0: install and run the test suite (5 min)

```bash
# xtb (static binary; or: conda install -c conda-forge xtb)
curl -fsSL https://github.com/grimme-lab/xtb/releases/download/v6.7.1/xtb-6.7.1-linux-x86_64.tar.xz | tar -xJ
export PATH="$PWD/xtb-dist/bin:$PATH"

git clone https://github.com/dhirendra-123/fukuimap && cd fukuimap
pip install -e ".[app,dft,dev]"
pytest -v
```

**Expected:** every test passes (84 tests, ~1.5 min on a laptop; the 5 CREST tests are skipped unless `crest` is installed). What they cover:

| Test file | What it proves |
|---|---|
| `test_descriptors.py` | formulas: f⁺, f⁻, f⁰, Δf; sum rules (Σf = 1, ΣΔf = 0); H folding conserves totals; μ, η, ω |
| `test_geometry.py` | SMILES/XYZ parsing, atom numbering kept in file order |
| `test_xtb_integration.py` | **our indices equal xtb's own `--vfukui` output; our IP/EA/ω equal `xtb --vomega`**; textbook sites (indole C3, acrolein β-C, nitrobenzene meta); radicals; anions |
| `test_orca.py` | parses **real ORCA 5.0 and 6.0 outputs**; charges sum to the total charge; ORCA 5 and 6 agree; non-vertical geometries are rejected; inputs have the right charges and multiplicities |
| `test_gaussian_qchem.py` | parses **real Gaussian 16 and Q-Chem 5.4 outputs**; reoriented geometries pass the vertical check after superposition; the same molecule gives the same f⁻ from ORCA, Gaussian and Q-Chem; programs cannot be mixed; input writers |
| `test_dft_pyscf.py` | **our Hirshfeld Fukui indices reproduce ORCA's to < 0.005 e per atom** for the same molecule, geometry, functional and basis |
| `test_crest_ensembles.py` | CREST keeps atom order and sorts by energy; CREST ensembles through the xtb and DFT engines (weights sum to 1, cubes from the lowest conformer); GFN-FF search with GFN2 re-optimisation. Skipped without `crest`; runs in CI |
| `test_charge_frontier.py` | experimental charge + frontier score: λ = 0 equals plain Fukui, sign conventions, CLI columns, the exact McNemar test used in the benchmark |
| `test_report_batch_ensemble.py` | report is self-contained and valid; NaN-safe; script injection escaped; Boltzmann weights sum to 1; batch mode; CLI |

No xtb or PySCF? The tests that need them are skipped, not failed. Install both to run everything.

---

## Level 1: reproduce the published numbers (10–60 min)

| Command | Runtime | Expected result |
|---|---|---|
| `python benchmark/run_benchmark.py` | ~30 s | default setting **29/31 (94%)**; chance 40% (`benchmark/RESULTS.md`) |
| `python benchmark/regiosqm/run_regiosqm.py run` | ~10 min (2 cores) | FukuiMap f⁻ **78.7%** top-1 on 525 compounds; RegioSQM20 85.5%; chance 28% |
| `python benchmark/run_ip_validation.py` | ~20 s | IP MAE: GFN2 **0.31 eV**, GFN1 1.21 eV |
| `python benchmark/run_dft_validation.py` | ~30–60 min | DFT (B3LYP/def2-SVP Hirshfeld) top-1 and xTB-vs-DFT rank agreement (`benchmark/DFT_VALIDATION.md`) |

Small differences (±1 case) can come from a different xtb or RDKit version changing the
conformer. Larger differences are a bug: please open an issue with your versions
(`xtb --version`, `python -c "import rdkit; print(rdkit.__version__)"`).

**How the benchmarks are scored.** Each case is an atom-mapped SMILES: map number 1 marks the
experimentally observed site(s), map number 2 the other plausible candidates. A case is a hit
when the top-ranked candidate is an observed site. "Chance" is the hit rate of picking a
candidate at random. Look at `benchmark/cases.csv` and add your own cases the same way.

---

## Level 2: check FukuiMap against your own ORCA calculation (1 afternoon)

Using Gaussian or Q-Chem instead? Replace `orca-inputs` / `orca` below with `gaussian-inputs` /
`gaussian` or `qchem-inputs` / `qchem`; everything else is the same.

This is the most convincing test, because it uses your own software, level of theory and molecules.

### 2a. Generate and run the inputs

```bash
fukuimap orca-inputs "c1ccc2[nH]ccc2c1" -o indole_job --optimize --nprocs 8
#   or from your own optimised geometry:
fukuimap orca-inputs --xyz my_opt.xyz -o job --method "wB97X-D3 def2-TZVP" --solvent water --model SMD
cd indole_job && bash run_fukui.sh          # or submit with your scheduler (examples/slurm_orca.sh)
```

Before going on, check:
* `opt.out` has **no imaginary frequencies**;
* all three single points end with `ORCA TERMINATED NORMALLY`;
* ⟨S²⟩ of `anion.out` and `cation.out` is close to 0.75 (FukuiMap warns if it is > 10% off).

### 2b. Parse and compare

```bash
fukuimap orca neutral.out anion.out cation.out --html dft_report.html --csv dft.csv
fukuimap --xyz opt.xyz --csv xtb.csv          # fast engine on the same geometry
```

```python
import pandas as pd
from scipy.stats import spearmanr
dft, xtb = pd.read_csv("dft.csv"), pd.read_csv("xtb.csv")
for k in ("f_minus", "f_plus", "dual"):
    print(k, "Spearman", round(spearmanr(dft[k], xtb[k])[0], 2),
          "| top DFT", dft.sort_values(k).atom.iloc[-1], "| top xTB", xtb.sort_values(k).atom.iloc[-1])
```

**What to look for:** the same top site, and Spearman ρ ≳ 0.8 over heavy atoms, is typical
for aromatics. Disagreement usually comes from near-ties (values within ~0.01) or from
charge-controlled chemistry, where neither method should be trusted without a transition state.

### 2c. Check the parser against ORCA's own numbers

Open `neutral.out`, find `HIRSHFELD ANALYSIS`, and compare a few atoms with the `q_N` column of
`dft.csv`. Then compute one f⁻ value by hand: `q(cation) − q(neutral)`, with hydrogens added
to their carbon. The numbers must match exactly.

### 2d. Optional: independent DFT check without ORCA

```bash
fukuimap dft --xyz opt.xyz --basis def2-svp --csv pyscf.csv --cubes-dir cubes/
```
Use the same functional and basis as ORCA (`--functional b3lyp` means ORCA's VWN5 B3LYP).
Condensed Hirshfeld Fukui indices should agree with ORCA's to a few thousandths. Open
`cubes/f_minus.cube` in VMD, Avogadro or ChemCraft to compare with ORCA's density difference
(`orca_plot`).

---

## Level 3: sanity checks for every result

Whatever the engine, a result is suspicious if any of these fail:

1. **Sum rules:** f⁺ and f⁻ each sum to 1.00 ± 0.01 over all atoms (or over heavy atoms with H
   folding); Δf sums to 0.
2. **Vertical:** the three calculations share one geometry (the ORCA route enforces this).
3. **Electronic states:** ions are doublets, ⟨S²⟩ is near 0.75, and SCF converged.
4. **Anions:** use implicit solvent; a gas-phase EA below about −3 eV signals an unbound
   electron, which makes f⁺ and ω meaningless.
5. **Near-ties:** if the top two sites differ by less than ~0.01, report both.
6. **Methyl groups:** a CH₃ ranking first in f⁻ or f⁰ is often a folding artefact; compare ring
   positions with each other.

---

## Level 4: tell us where it fails

Found a molecule where the top site is wrong? That is valuable. Add it to
`benchmark/cases.csv` (atom-mapped SMILES, map 1 = observed site, with a literature
reference in the note column) and open a pull request. The benchmark grows and the failure
modes become documented.
