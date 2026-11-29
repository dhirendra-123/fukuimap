# FukuiMap vs RegioSQM20

Compounds: 535 | computed: 532 | failed: 3

| Method (top-1 site is an observed site) | Hit rate |
|---|---|
| FukuiMap f⁻ (GFN1 // GFN2, default) | 413/525 (78.7%) |
| FukuiMap dual descriptor (most negative) | 373/525 (71.0%) |
| RegioSQM20, input tautomer (proton affinities) | 449/525 (85.5%) |
| Random choice among aromatic C–H | 28.0% |

RegioSQM20's own verdicts on this set (with tautomers): correct 493, semi 21, fail 18
Agreement FukuiMap vs RegioSQM20 (both right or both wrong): 78.3%
Median FukuiMap time per molecule: 0.5 s
