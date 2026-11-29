# DFT validation (PySCF B3LYP/def2-svp, Hirshfeld) on 31 textbook cases

| | Top-1 hits |
|---|---|
| DFT Hirshfeld Fukui | 26/31 |
| GFN1-xTB Fukui (FukuiMap default) | 29/31 |

Median Spearman ρ (xTB vs DFT ranking of candidate sites): 0.91
Same predicted site (or both an observed site): 28/31
Median DFT time per molecule: 72 s

DFT misses: nitrobenzene, benzaldehyde, benzonitrile, pyridine (EAS), 1-chloro-2-4-dinitrobenzene
xTB misses: benzonitrile, 1-chloro-2-4-dinitrobenzene
