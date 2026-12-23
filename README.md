# FukuiMap ⚗️

**Open, validated reactivity maps: from a SMILES in seconds, or from your own ORCA, Gaussian or Q-Chem calculations.**

FukuiMap computes condensed Fukui functions (f⁺, f⁻, f⁰), the dual descriptor, Parr functions and
global conceptual-DFT indices, and shows them in an interactive 3D/2D report. There are three
engines behind one interface:

| Engine | Command | Speed | Use it for |
|---|---|---|---|
| **GFN-xTB** | `fukuimap "SMILES"` | ~1 s / molecule | screening, batch, conformer ensembles (RDKit or CREST) |
| **DFT (PySCF)** | `fukuimap dft "SMILES"` | 15 s – few min | Hirshfeld charges and real-space isosurfaces, no licence |
| **Your DFT runs** | `fukuimap orca-inputs` → cluster → `fukuimap orca *.out` (also `gaussian`, `qchem`) | your queue | publication-level numbers at your level of theory |

[![tests](https://github.com/dhirendra-123/fukuimap/actions/workflows/tests.yml/badge.svg)](https://github.com/dhirendra-123/fukuimap/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**New in 0.3.0:** Gaussian and Q-Chem outputs, CREST conformer ensembles, conformer averaging
at DFT level, and a tested (and rejected) charge correction for the meta-director cases.
See the [changelog](CHANGELOG.md).

**Live demo reports** (open in your browser, rotate, click between f⁺, f⁻ and the dual descriptor):
[indole · xTB](https://dhirendra-123.github.io/fukuimap/examples/demo/indole_xtb.html) ·
[cyclohexenone · DFT with isosurfaces](https://dhirendra-123.github.io/fukuimap/examples/demo/cyclohexenone_dft.html) ·
[divinylbenzene · ORCA outputs](https://dhirendra-123.github.io/fukuimap/examples/demo/divinylbenzene_orca.html)

![Interactive report](docs/report_overview.png)

![Display modes](docs/report_modes.png)

## Why FukuiMap

Fukui functions are the standard first look at regioselectivity, but computing them properly
means three vertical calculations (N, N+1, N−1 electrons) at one geometry, consistent charges,
subtraction, hydrogen bookkeeping and a figure. FukuiMap automates that whole loop, and it
is built around three commitments:

1. **ORCA end to end.** It writes the three inputs (plus an optional optimisation and a SLURM
   template) and reads the outputs back in any order, gzipped or not. It refuses non-vertical
   geometries and flags spin contamination. Hirshfeld, Mulliken, Löwdin and CHELPG charges are
   all supported, and atom labels follow your ORCA numbering. Gaussian (09/16) and Q-Chem (5/6)
   work the same way (`fukuimap gaussian-inputs` / `gaussian`, `qchem-inputs` / `qchem`), with
   Hirshfeld, CM5, Mulliken, CHELPG and Merz-Kollman charges; their reoriented geometries are
   superimposed before the vertical check.
2. **Validated in public.** Every default is backed by a benchmark you can rerun, including a
   head-to-head on RegioSQM20's own 525-compound dataset that FukuiMap does not win (details
   below).
3. **Interactive, not static.** Fukui-coloured molecular surfaces, real DFT isosurfaces, and
   linked bar chart, 2D map and table, with SVG, 600-dpi PNG and CSV export. A single HTML file
   that works offline.

### How it compares

| | FukuiMap | Multiwfn | ChemTools | morfeus | Rowan | RegioSQM20 | ADF (SCM) |
|---|---|---|---|---|---|---|---|
| Licence / cost | MIT, free | free for academic use | GPL-3, free | MIT, free | commercial (credits) | MIT, free | commercial |
| Interface | web app, CLI, Python, HTML report | interactive menus, command-line mode | Python library | Python library | web platform, API | web server, CLI | desktop GUI |
| Descriptors | f⁺ f⁻ f⁰, Δf, Parr, μ η ω | full conceptual-DFT suite, real space | Fukui, Δf, CDFT globals | Fukui, CDFT globals | Fukui indices, ω | EAS sites only | Fukui, Δf |
| Engines | GFN-xTB, PySCF DFT, ORCA / Gaussian / Q-Chem outputs | wavefunctions from most QM codes, incl. ORCA | wavefunction files | GFN-xTB | GFN1/GFN2-xTB Fukui | GFN2-xTB proton affinities | ADF DFT |
| Self-hostable | yes (Docker) | n/a | n/a | n/a | no | yes | n/a |
| Reproducible benchmark in repo | yes | – | – | – | – | yes | – |

**Already using Multiwfn or ChemTools?** They are the deeper analysis tools, and FukuiMap does
not try to replace them. What FukuiMap adds is the loop around the analysis: SMILES-to-map
screening in a second, the three ORCA inputs written for you, a refusal to proceed when the
geometries are not vertical, batch runs, a public benchmark, and a report you can send to a
colleague.

## Quick start

```bash
# xtb (static binary; or: conda install -c conda-forge xtb)
curl -fsSL https://github.com/grimme-lab/xtb/releases/download/v6.7.1/xtb-6.7.1-linux-x86_64.tar.xz | tar -xJ
export PATH="$PWD/xtb-dist/bin:$PATH"

git clone https://github.com/dhirendra-123/fukuimap && cd fukuimap
pip install -e ".[app,dft]"
```

```bash
# 1. Fast map, interactive report
fukuimap "c1ccc2[nH]ccc2c1" --html indole.html

# 2. Flexible molecule: Boltzmann average over 10 conformers, in water
fukuimap xtb "CCCC(=O)c1ccccc1" --ensemble 10 --solvent water --csv out.csv
#    ...with a CREST conformer search instead of RDKit (needs: conda install -c conda-forge crest)
fukuimap xtb "CCCC(=O)c1ccccc1" --crest --ensemble 10 --solvent water
#    ...and at DFT level, Boltzmann-weighted by DFT energies
fukuimap dft "CCCC(=O)c1ccccc1" --crest --ensemble 5 --html butyrophenone.html

# 3. DFT with Hirshfeld charges + isosurface cube files (free, PySCF)
fukuimap dft "O=C1CCCC=C1" --basis def2-svp --html enone.html --cubes-dir cubes/

# 4. ORCA: write inputs, run on your cluster, read back
fukuimap orca-inputs "c1ccc2[nH]ccc2c1" -o job --optimize --solvent water --model SMD --nprocs 8
bash job/run_fukui.sh                     # or sbatch examples/slurm_orca.sh
fukuimap orca job/neutral.out job/anion.out job/cation.out --html job/report.html
# Gaussian and Q-Chem: same pattern
fukuimap gaussian-inputs "c1ccc2[nH]ccc2c1" -o g16job --solvent water   # then: fukuimap gaussian g16job/*.log
fukuimap qchem-inputs --xyz my_geometry.xyz -o qcjob                    # then: fukuimap qchem qcjob/*.out

# 5. Batch
fukuimap batch examples/molecules.csv -o results.csv --sites sites.csv

# 6. Web app
streamlit run app/streamlit_app.py
```

```text
SMILES: c1ccc2[nH]ccc2c1   charge 0   multiplicity 1
Method: GFN1-xTB single points (CM5 charges) on GFN2-xTB geometry, gas phase; global indices from GFN2-xTB energies
IP 7.90 eV | EA -1.55 eV | hardness 9.45 eV | electrophilicity ω 0.53 eV
 f⁻ electrophilic attack      : C7 (0.190), C9 (0.153), C3 (0.145)      ← C7 is indole C3 ✔
```

Python:

```python
import fukuimap as fm
res = fm.analyze("COc1cc(C)ccc1[O-]", solvent="water")        # or fm.from_outputs(*files): ORCA/Gaussian/Q-Chem
res.top("f_minus", 3)                                          # pandas DataFrame
fm.save_report(res, "report.html")
```

The demo reports in [`examples/demo/`](examples/demo) are also live at the links at the top of
this page; each is a single HTML file that works offline once downloaded.

## Validation

| Check | Result | Reproduce |
|---|---|---|
| Our indices vs xtb's built-in `--vfukui` / `--vomega` | identical (≤ 0.002 e, ≤ 0.01 eV) | `pytest tests/test_xtb_integration.py` |
| 31 textbook cases (EAS o/p and meta, heterocycles, Michael, SNAr) | **29/31 (94%)** top-1; chance 40% | `python benchmark/run_benchmark.py` |
| RegioSQM20's literature EAS set, 525 compounds | FukuiMap **78.7%** · RegioSQM20 **85.5%** · chance 28% | `python benchmark/regiosqm/run_regiosqm.py run` |
| … when both methods pick the same site (72% of cases) | correct **93.4%** | same |
| Vertical IPs vs experiment (10 molecules) | GFN2 MAE **0.31 eV** (GFN1: 1.21 eV) | `python benchmark/run_ip_validation.py` |
| FukuiMap's PySCF Hirshfeld vs ORCA's Hirshfeld (same level) | f⁻ within **0.0035 e** per atom, same top sites | `pytest tests/test_dft_pyscf.py` |
| Same molecule and level read from ORCA, Gaussian and Q-Chem outputs | f⁻ agrees within **0.0004 e** (Mulliken, ORCA vs Gaussian) and **0.0036 e** (Hirshfeld, ORCA vs Q-Chem) | `pytest tests/test_gaussian_qchem.py` |
| DFT (B3LYP/def2-SVP Hirshfeld) on the 31 textbook cases | **26/31** top-1 (xTB default: 29/31); xTB vs DFT site ranking Spearman ρ **0.91**, same top site 28/31 | `python benchmark/run_dft_validation.py` |
| Adding a charge term (f⁻ − λq, f⁺ + λq) to fix the charge-controlled misses | no gain: +0.4 points on RegioSQM20 (p = 0.50), and no λ fixes the meta directors or SNAr | `python benchmark/charge_frontier/analyse.py` |

**Honest reading.** For electrophilic aromatic substitution, RegioSQM20's σ-complex approach is
more accurate. Use it when EAS is all you need. FukuiMap is about 100× faster (0.5 s median),
handles nucleophilic and radical attack, and its agreement with RegioSQM20 is a useful
confidence signal. Its misses are documented in `benchmark/`. At DFT level, all five misses are
deactivated rings (meta directors, pyridine) or SNAr: charge-controlled chemistry where pure
frontier descriptors are known to be weak. Adding an atomic-charge term does not fix them
(`benchmark/charge_frontier/`). GFN1's better score on those cases should be read as
partly fortuitous, not as "xTB beats DFT". Method details and every
default's justification are in **[docs/METHODS.md](docs/METHODS.md)**. A step-by-step guide to
checking all of this yourself, including against your own ORCA runs, is in
**[docs/TESTING.md](docs/TESTING.md)**.

## Case study: lignin G-unit condensation sites

Creosol (2-methoxy-4-methylphenol) is a minimal guaiacyl unit. Ranking the free ring C–H
positions by f⁻ (GFN-xTB, water):

| Species | 1st | 2nd | 3rd |
|---|---|---|---|
| Neutral phenol | **C6** (0.139) | C5 (0.096) | C2 (0.075) |
| Phenolate (alkaline) | **C5** (0.142) | C6 (0.095) | C2 (0.081) |

Deprotonation moves the most nucleophilic position from C6 (para to OMe) to C5 (ortho to O⁻),
consistent with base-catalysed hydroxymethylation of G-units at C5. Use it as a fast screen
before NEB/TS work, then confirm with `fukuimap orca-inputs` at your production level.

## Limitations

* Fukui indices are an electronic, frontier-orbital guide: they ignore sterics, product
  stability and charge control. Confirm key conclusions with transition states.
* CH₃ groups can rank high in f⁻/f⁰ after H folding; compare like with like.
* Anions need implicit solvent (gas-phase N+1 states are often unbound; the tools warn you).
* The PySCF engine is meant for small and medium molecules (≲ 40 atoms with def2-SVP).

## Deploy your own instance

`docker build -t fukuimap . && docker run -p 7860:7860 fukuimap`. For a free public URL, create
a **Hugging Face Space** (Docker SDK), push the repo, and add this header to the Space's README:

```yaml
---
title: FukuiMap
emoji: ⚗️
sdk: docker
app_port: 7860
---
```

## Roadmap

- [x] DFT-level Fukui from ORCA outputs (Hirshfeld / Mulliken / Löwdin / CHELPG, Parr functions)
- [x] Free DFT engine with real-space isosurfaces (PySCF)
- [x] Conformer-ensemble Boltzmann averaging, batch mode
- [x] Head-to-head benchmark against RegioSQM20
- [x] Gaussian and Q-Chem output parsers and input writers
- [x] CREST conformer ensembles; conformer averaging for the DFT engine
- [x] Charge + frontier score for the meta-director cases: tested, and it does not help
      ([results](benchmark/charge_frontier/RESULTS.md)); kept as an experimental option
- [ ] σ-complex (Wheland/Meisenheimer) energies for deactivated rings and SNAr, the approach
      the test above points to
- [ ] PyPI release (`pip install fukuimap`)

## Citing

Please cite this repository (`CITATION.cff`) and the methods it builds on: xtb (Bannwarth *et
al.*, *WIREs CMS* 2021, 11, e1493), PySCF (Sun *et al.*, *JCP* 2020, 153, 024109), condensed
Fukui functions (Yang & Mortier, *JACS* 1986, 108, 5708), the dual descriptor (Morell *et al.*,
*JPCA* 2005, 109, 205), Parr functions (Domingo *et al.*, *RSC Adv.* 2013, 3, 1486) and the
electrophilicity index (Parr *et al.*, *JACS* 1999, 121, 1922).

**Data and code used:** RDKit; 3Dmol.js (BSD-3, vendored); ORCA, Gaussian and Q-Chem test outputs from the
cclib test suite (BSD-3, `tests/data/`); the RegioSQM20 benchmark set from
[jensengroup/SI_RegioSQM20](https://github.com/jensengroup/SI_RegioSQM20) (MIT,
`benchmark/regiosqm/`).

## License

MIT. xtb (LGPL-3.0) is called as an external program and not bundled. FukuiMap only reads ORCA,
Gaussian and Q-Chem outputs; those programs have their own licences.
