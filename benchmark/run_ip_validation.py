"""Which GFN level gives better global descriptors? Vertical IPs vs experiment.

Experimental vertical ionisation energies (photoelectron spectroscopy; NIST
Chemistry WebBook values). FukuiMap uses GFN2 energies for global indices by
default because of this comparison.

    python benchmark/run_ip_validation.py
"""

from pathlib import Path

import numpy as np

import fukuimap as fm

HERE = Path(__file__).parent
REF = {  # SMILES: vertical IP (eV)
    "C=C": 10.68, "O": 12.62, "CC(C)=O": 9.71, "C=CC=O": 10.11, "c1ccccc1": 9.25,
    "Cc1ccccc1": 8.83, "c1ccncc1": 9.60, "c1ccoc1": 8.88, "c1ccc2[nH]ccc2c1": 7.90,
    "c1ccc2ccccc2c1": 8.15,
}


def main() -> None:
    rows, err = [], {1: [], 2: []}
    for smi, ip in REF.items():
        vals = {}
        for g in (1, 2):
            v = fm.analyze(smi, gfn=g, global_gfn=g).global_descriptors["IP_eV"]
            vals[g] = v
            err[g].append(v - ip)
        rows.append(f"| `{smi}` | {ip:.2f} | {vals[1]:.2f} | {vals[2]:.2f} |")
    out = ["# Vertical ionisation energies: GFN1 vs GFN2 (with xtb's IPEA shift)", "",
           "| Molecule | Exp. | GFN1 | GFN2 |", "|---|---|---|---|", *rows, ""]
    for g in (1, 2):
        out.append(f"GFN{g}: MAE {np.mean(np.abs(err[g])):.2f} eV, mean signed error {np.mean(err[g]):+.2f} eV")
    (HERE / "IP_VALIDATION.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
