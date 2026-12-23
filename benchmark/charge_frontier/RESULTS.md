# Charge + frontier score ("Fukui-weighted electrostatics")

Score: s = f⁻ − λ·q for electrophilic attack, s = f⁺ + λ·q for nucleophilic attack
(q = condensed charge of the neutral molecule, same scheme as the Fukui index).
Protocol fixed in advance; see the docstring of `analyse.py`.

## 1. RegioSQM20 literature EAS set (xTB level, 525 compounds)

| | Top-1 hit rate |
|---|---|
| Plain f⁻ (λ = 0, current default) | 78.7% (413/525) |
| Charge + frontier, λ chosen by 5-fold CV (20 repeats) | 79.0% (range 78.3–79.4%) |
| Charge + frontier, λ fitted on all 525 (in-sample, optimistic) | 79.4% at λ = 0.05 |

λ chosen on the training folds: median 0.05, range 0–0.05.
McNemar (out-of-fold vs λ = 0, first repeat): λ = 0 alone right 8, combined alone right 12, exact p = 0.503 (median over the 20 repeats: p = 0.503).

## 2. Independent test: 31 textbook cases, λ frozen at 0.05 (never tuned on these)

| Level | Plain Fukui | Charge + frontier | Fixed | Broken |
|---|---|---|---|---|
| GFN1-xTB (CM5) | 29/31 | 28/31 | – | benzofuran |
| B3LYP/def2-SVP (Hirshfeld) | 26/31 | 27/31 | pyridine (EAS) | – |

## 3. Exploratory, after the fact: could any λ fix the misses?

Not part of the protocol: every λ on the grid (0 to 2) was tried on the textbook cases.

* GFN1-xTB: misses at λ = 0 and the λ that would fix them: benzonitrile (never); 1-chloro-2-4-dinitrobenzene (never). Best score over the whole grid: 29/31.
* DFT: misses at λ = 0 and the λ that would fix them: nitrobenzene (never); benzaldehyde (never); benzonitrile (never); pyridine (EAS) (λ ≥ 0.05); 1-chloro-2-4-dinitrobenzene (never). Best score over the whole grid: 27/31.

No λ rescues the meta directors or the SNAr case: a charge term built from condensed atomic charges does not reproduce charge control in these reactions, where the selectivity follows the stability of the σ-complex intermediate (Wheland for EAS, Meisenheimer for SNAr; RegioSQM20 computes the former). Larger λ only breaks cases plain Fukui gets right (curves in `lambda_curves.csv`).

## Verdict

Cross-validated change on RegioSQM20: +0.4 points; McNemar p = 0.503; textbook score drops at one or both levels.

**Not adopted as the default.** It stays available as an experimental option (`--charge-frontier LAMBDA`, `FukuiResult.charge_frontier(lam)`), and the result is on record here.

Full λ curves: `lambda_curves.csv`.
