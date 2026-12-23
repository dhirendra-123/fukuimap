# FukuiMap: methods

This document describes exactly what FukuiMap computes, how, and why each default was chosen.
Every number quoted here can be regenerated with the scripts in `benchmark/` (see
[TESTING.md](TESTING.md)).

## 1. Theory

Conceptual DFT describes how a molecule's energy and electron density respond to a change in
the number of electrons *N* at a fixed external potential (fixed nuclei).

**Fukui function.** *f*(**r**) = (∂ρ(**r**)/∂*N*)<sub>v</sub>. Because *E*(*N*) has a derivative
discontinuity at integer *N*, it is evaluated by finite differences from the left and right,
at one fixed geometry (vertical):

| | Real space | Condensed to atom *k* (charges *q*) | Meaning |
|---|---|---|---|
| f⁺ | ρ<sub>N+1</sub>(**r**) − ρ<sub>N</sub>(**r**) | *q*<sub>k</sub>(N) − *q*<sub>k</sub>(N+1) | where an added electron goes → site attacked by a **nucleophile** |
| f⁻ | ρ<sub>N</sub>(**r**) − ρ<sub>N−1</sub>(**r**) | *q*<sub>k</sub>(N−1) − *q*<sub>k</sub>(N) | where an electron is removed from → site attacked by an **electrophile** |
| f⁰ | ½(f⁺ + f⁻) | ½(f⁺<sub>k</sub> + f⁻<sub>k</sub>) | radical attack |
| Δf | f⁺ − f⁻ | f⁺<sub>k</sub> − f⁻<sub>k</sub> | dual descriptor: > 0 electrophilic, < 0 nucleophilic |

Condensed indices follow Yang & Mortier (*JACS* 1986, 108, 5708); the dual descriptor follows
Morell, Grand & Toro-Labbé (*JPCA* 2005, 109, 205). Condensed f⁺ and f⁻ each sum to exactly 1
over all atoms (one electron added or removed) and Δf sums to 0. FukuiMap checks these sum rules
in its tests.

**Parr functions** (Domingo, Pérez & Sáez, *RSC Adv.* 2013, 3, 1486) are the atomic spin
populations of the radical anion (P⁺, nucleophilic attack on the parent) and radical cation
(P⁻, electrophilic attack), computed at the parent geometry. They need spin populations, so
they are available from the DFT and ORCA engines (not from GFN-xTB).

**Global indices** (Parr, Szentpály & Liu, *JACS* 1999, 121, 1922) from the vertical ionisation
energy IP = *E*(N−1) − *E*(N) and electron affinity EA = *E*(N) − *E*(N+1):
chemical potential μ = −(IP+EA)/2, hardness η = IP − EA, softness S = 1/η, electrophilicity
ω = μ²/2η. Local electrophilicity is ω·f⁺<sub>k</sub>.

**Hydrogen folding.** With most charge schemes a sizeable share of the frontier density sits on
hydrogens. The chemical question ("which carbon reacts?") concerns the C–H unit, so by default
each hydrogen's value is added to its bonded heavy atom (`--no-condense-h` turns this off).
Folding conserves the sum rules. Consequence: CH₃ groups can look large in f⁻/f⁰ because three
H values add up. Compare like with like (e.g. ring C–H positions with each other).

## 2. The three engines

All engines produce the same `FukuiResult`, so the report, CLI and app work identically.

### 2.1 Fast engine: GFN-xTB (`fukuimap "SMILES"`)

1. SMILES → RDKit ETKDGv3 conformers (default 10) → MMFF94 optimisation → lowest conformer.
2. GFN2-xTB geometry optimisation (`--opt normal`), optional ALPB implicit solvent.
3. Three vertical **GFN1-xTB** single points (N, N+1, N−1; ions as doublets via `--uhf`) →
   **CM5 charges** → condensed indices.
4. Three vertical **GFN2-xTB** single points → total energies → IP, EA, μ, η, ω, using the
   empirical IP/EA shift xtb itself applies (4.8455 eV; Ásgeirsson, Bauer & Grimme,
   *Chem. Sci.* 2017, 8, 4879). The results match `xtb --vomega` to 0.01 eV (tested).

*Why GFN1 charges?* On the 31-case textbook set GFN1 (CM5) charges rank an observed site first
in 29/31 cases against 25/31 for GFN2's Mulliken-type charges (`benchmark/RESULTS.md`).
*Why GFN2 energies?* Against 10 experimental vertical IPs, GFN2 has a mean absolute error of
0.31 eV against 1.21 eV for GFN1 (`benchmark/IP_VALIDATION.md`).

**Conformer ensembles** (`--ensemble N`): N RMS-pruned conformers are GFN2-optimised,
duplicates (ΔE < 0.05 kcal/mol) removed, those within 3 kcal/mol kept and Boltzmann-weighted
at 298.15 K by their GFN2 energies. Charges and energies are averaged with these weights. The
weights are stored in `result.settings["boltzmann_weights"]`.

**CREST ensembles** (`--crest`, needs the [CREST](https://github.com/grimme-lab/crest) program,
`conda install -c conda-forge crest`): instead of RDKit conformers, a CREST metadynamics search
(`--quick` by default, `--crest-full` for the full search) starting from the lowest RDKit
conformer or your XYZ, at GFN2-xTB with the same ALPB solvent, charge and unpaired electrons.
CREST returns unique conformers within `--ewin` (default 3 kcal/mol) in input atom order; the
`--ensemble N` lowest are kept (`N = 1`: CREST's global minimum) and Boltzmann-weighted by their
GFN2 energies. Near-degenerate CREST conformers are not merged, because they are distinct
structures and merging would bias the weights. `--crest-level gfnff` runs the faster force-field
search and re-optimises each kept conformer with GFN2-xTB. Typical cost on 2 cores: 7 s for
ethanol, 13 s for propanol, about 2 min for butyrophenone (23 atoms) with `--quick`.
Use it for flexible molecules (chains, macrocycles, lignin dimers); for rigid ones the RDKit
ensemble gives the same answer (butyrophenone: same top f⁺ site, values within 0.002 e).

### 2.2 DFT engine: PySCF (`fukuimap dft "SMILES"`)

1. Geometry: GFN2-xTB as above (SMILES) or your XYZ as given.
2. Three Kohn–Sham calculations, default **B3LYP/def2-SVP** with density fitting, RKS for
   closed-shell and UKS for open-shell species, optional C-PCM solvent. `b3lyp` means ORCA's
   definition (VWN5 local correlation). PySCF's own `b3lyp` string can follow Gaussian (VWN3),
   which shifts total energies by about 0.25 Eh for a 20-atom molecule. Use `b3lyp_g` for the
   Gaussian variant.
3. **Hirshfeld charges and spin populations**, implemented in FukuiMap (PySCF has none):
   ρ<sub>A</sub><sup>0</sup> are PySCF's spherically averaged free-atom densities (the same ones
   behind its `atom` initial guess) in the molecular basis. Hirshfeld weights
   *w*<sub>A</sub> = ρ<sub>A</sub><sup>0</sup>/Σρ<sup>0</sup> are integrated with the molecular DFT
   grid (level 3). The promolecule is identical for N, N±1, so differences are consistent. The
   small grid integration error (~10⁻⁵ e) is spread evenly so that charges sum exactly.
4. **Real-space Fukui functions** f⁺(**r**), f⁻(**r**), Δf(**r**) on a cube grid (0.35 bohr,
   3.5 bohr margin), written as Gaussian cube files and shown as isosurfaces in the report.

*Cross-check against ORCA.* For divinylbenzene (B3LYP/STO-3G, ORCA 6.0 output from the cclib
test suite) FukuiMap's PySCF route reproduces ORCA's vertical IP exactly (6.072 eV) and ORCA's
Hirshfeld f⁻ to within 0.0035 e per atom (Spearman 0.985 over heavy atoms, same top sites).
Absolute Hirshfeld charges differ by ~0.014 e because the free-atom reference densities differ;
that offset cancels in Fukui differences (`tests/test_dft_pyscf.py::test_hirshfeld_matches_orca`).

**Conformer averaging** (`fukuimap dft "SMILES" --ensemble N`, optionally `--crest`): conformers
come from the xtb pipeline (RDKit or CREST, GFN2 geometries), the three DFT single points run on
each, and charges, spins and energies are Boltzmann-averaged with weights from the **DFT** energies
of the neutral molecule (conformers more than `--ewin` above the lowest are dropped). Cube files
are written for the lowest conformer only: averaging real-space densities over conformers that
sit in different orientations has no meaning. From an XYZ start an ensemble needs `--crest`.

### 2.3 ORCA route (`fukuimap orca-inputs` → your cluster → `fukuimap orca`)

**Inputs.** `fukuimap orca-inputs "SMILES" -o job/ [--optimize] [--solvent water --model SMD]`
writes:

* `opt.inp` (with `--optimize`): neutral `TightOpt Freq` at `--opt-method`
  (default B3LYP D3BJ def2-SVP). Check for zero imaginary frequencies before trusting the rest.
* `neutral.inp`, `anion.inp`, `cation.inp`: single points at `--method` (default
  B3LYP D3BJ def2-TZVP, `TightSCF`), ions with `UKS` and multiplicity 2, all reading the same
  geometry (`* xyzfile q m opt.xyz` after an optimisation, otherwise inline coordinates).
  Every input requests Hirshfeld analysis (`%output print[p_hirshfeld] 1 end`) and CHELPG
  charges. Mulliken and Löwdin are printed by default.
* `run_fukui.sh`: runs the jobs in order and prints the parse command.

**Parsing.** `fukuimap orca neutral.out anion.out cation.out --html report.html`

* Files may be given in any order and may be gzipped; they are identified by total charge.
  Two files (parent + one ion) give the half of the descriptors that ion supports.
* Charge schemes: `hirshfeld` (default), `mulliken`, `loewdin`, `chelpg`.
* Safety checks: all geometries must agree to 0.001 Å (otherwise an error: Fukui functions
  require vertical single points), identical atoms, normal termination, identical keywords
  apart from RKS/UKS, identical solvation, and spin contamination of the ions
  (warning when ⟨S²⟩ exceeds the ideal value by > 10%).
* Parr functions from the ions' spin populations (same scheme, Mulliken as fallback).
* Tested on real ORCA 5.0 and 6.0 outputs; all 54 ORCA outputs in the cclib test suite parse.

**Which charge scheme?** Hirshfeld is the usual choice for Fukui indices: it is nearly
basis-set independent and rarely gives negative condensed values. Mulliken and Löwdin depend
strongly on the basis set (avoid with diffuse functions). CHELPG fits the electrostatic
potential and can be unstable for buried atoms.

### 2.4 Gaussian and Q-Chem routes

Same workflow and the same checks as ORCA, through one shared code path
(`fukuimap.qmoutputs.from_outputs`; the program is detected from the file).

* **Gaussian 09/16.** `fukuimap gaussian-inputs` writes `neutral.gjf`, `anion.gjf`, `cation.gjf`
  (route `#p <method> pop=hirshfeld nosymm scf=tight`, ions with a `U` prefix, optional
  `scrf=(smd,solvent=...)`), and with `--optimize` an `opt.gjf` whose checkpoint the single points
  read (`%oldchk=opt.chk`, `geom=check`). `fukuimap gaussian *.log` reads Mulliken (always
  printed), Hirshfeld and CM5 (`pop=hirshfeld`), CHELPG (`pop=chelpg`) and Merz-Kollman (`pop=mk`)
  charges, Mulliken and Hirshfeld spin densities, ⟨S²⟩ before annihilation, the route, the
  functional and basis. Geometry: the last `Input orientation` block (atom order as in your
  input), else `Standard orientation`.
* **Q-Chem 5/6.** `fukuimap qchem-inputs` writes three inputs with `HIRSHFELD`, `CHELPG`,
  `SYM_IGNORE` and `UNRESTRICTED` (ions) in `$rem`, optional SMD or PCM solvent. Give your own
  geometry with `--xyz`; `$molecule read` is not supported. `fukuimap qchem *.out` reads
  Mulliken, Hirshfeld, CM5, CHELPG and Merz-Kollman tables, ⟨S²⟩, method and basis.
* **Reoriented geometries.** Both programs may rotate the molecule differently in each job, so the
  vertical check superimposes the structures (Kabsch) before comparing: the largest atomic
  displacement must be below 0.001 Å. Atoms must be in the same order in all three files.
* **Damaged tables.** If a charge table appears more than once, the last one that sums to the
  total charge and has no atomic charge beyond ±3 e is used (one Q-Chem 5.4 output prints a
  per-orbital table under the ChElPG header; it is skipped).
* **Cross-check.** For divinylbenzene (B3LYP/STO-3G, cclib test outputs) the condensed f⁻ from
  Gaussian 16 agrees with ORCA 6 to 0.0004 e per atom (Mulliken) and Q-Chem 5.4 agrees with
  ORCA 6 to 0.0036 e (Hirshfeld); `tests/test_gaussian_qchem.py`.

### 2.5 Experimental: charge + frontier score (`--charge-frontier LAMBDA`)

Plain Fukui indices miss charge-controlled selectivity: meta directors (nitrobenzene,
benzaldehyde, benzonitrile), pyridine EAS and SNAr. The obvious fix, in the spirit of the
Klopman–Salem picture, adds an electrostatic term built from the condensed charge q of the
neutral molecule: s⁻ = f⁻ − λq for electrophilic attack and s⁺ = f⁺ + λq for nucleophilic attack.

It was tested with a protocol fixed in advance (`benchmark/charge_frontier/analyse.py`): λ chosen
by cross-validation on RegioSQM20's 525 EAS cases, then frozen and tested on the 31 textbook
cases at xTB and DFT level. Result: +0.4 points on RegioSQM20 (not significant, McNemar
p = 0.50); on the textbook set it fixes pyridine at DFT level but breaks benzofuran at xTB level.
Trying every λ from 0 to 2 afterwards, none fixes the meta directors or the SNAr case at either
level, and larger λ breaks cases plain Fukui gets right. So it is not the default. It remains
available for your own systems (`FukuiResult.charge_frontier(lam)`, `--charge-frontier`), with no
default λ because none is validated. The test points to σ-complex energies as the way forward
for these reactions. Full results: `benchmark/charge_frontier/RESULTS.md`.

## 3. Interactive report

`--html report.html` (and the web app) produce one self-contained HTML file (3Dmol.js 2.5.5,
BSD-3, is inlined; no internet needed):

* descriptor switcher (f⁻, f⁺, f⁰, Δf and, when available, P⁻, P⁺);
* three 3D modes: a van der Waals surface coloured by the condensed index of the nearest atom,
  sized spheres, or real-space isosurfaces (DFT engine; adjustable isovalue);
* a ranked bar chart, an RDKit 2D depiction with coloured atom discs, and a sortable table, all
  linked: hovering or tapping any atom, bar, disc or row highlights it everywhere and shows all
  descriptor values;
* palettes (Ember, colour-blind-safe Viridis, Mono) with a numeric colour bar;
* export: 3D PNG at 3× screen resolution, 2D SVG (vector) and 2D PNG at 600 dpi, CSV.

## 4. Defaults at a glance

| Setting | Default | Evidence |
|---|---|---|
| Charges for site indices (xTB) | GFN1-xTB (CM5) | 29/31 vs 25/31 (GFN2) on textbook set |
| Geometry | GFN2-xTB | standard; GFN1 geometry gives the same 29/31 |
| Global indices (xTB) | GFN2 energies + IPEA shift | IP MAE 0.31 eV vs 1.21 eV (GFN1) |
| H folding | on | 29/31 vs 28/31 without |
| DFT level | B3LYP(VWN5)/def2-SVP, Hirshfeld | widely used for condensed Fukui; matches ORCA |
| ORCA single points | B3LYP D3BJ def2-TZVP, Hirshfeld + CHELPG | change with `--method` |

## 5. Limitations

* Fukui indices describe the initial electronic response. They ignore sterics, product
  stability and kinetic effects beyond the frontier picture, and fail for charge-controlled
  reactions (e.g. SNAr ipso attack, hard–hard interactions). Confirm key conclusions with
  transition-state calculations.
* On the 31 textbook cases, DFT (B3LYP/def2-SVP Hirshfeld) gets 26/31. Its five misses are
  nitrobenzene, benzaldehyde, benzonitrile, pyridine (EAS) and SNAr on 1-chloro-2,4-dinitrobenzene:
  deactivated or charge-controlled cases. GFN1-xTB CM5 indices get 29/31 and rank sites like DFT
  (median Spearman 0.91), but their extra meta-director hits are probably partly fortuitous
  (`benchmark/DFT_VALIDATION.md`).
* For electrophilic aromatic substitution specifically, σ-complex (proton affinity) methods
  such as RegioSQM20 are more accurate (85.5% vs 78.7% top-1 on the same 525 compounds);
  FukuiMap is about 100× faster and also covers nucleophilic and radical attack.
* Anions in the gas phase often have an unbound N+1 state; use implicit solvent.
* GFN-xTB charges are semi-empirical: use the DFT or ORCA route for publication numbers.
