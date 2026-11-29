"""DFT-level validation: B3LYP/def2-SVP Hirshfeld Fukui (PySCF) on the 31 textbook cases.

Reports (1) top-1 regioselectivity hits at DFT level and (2) how well the fast
GFN1-xTB indices reproduce the DFT ranking (Spearman rho over candidate sites),
using the same GFN2-xTB geometry for both.

    python benchmark/run_dft_validation.py            # ~20-40 min on a laptop
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import fukuimap as fm
from fukuimap.dft_pyscf import analyze_dft

HERE = Path(__file__).parent
OUT = HERE / "dft_validation.jsonl"


def main(basis: str = "def2-svp") -> None:
    from run_benchmark import mapped_atoms

    cases = list(csv.DictReader(open(HERE / "cases.csv")))
    done = {json.loads(x)["name"] for x in OUT.read_text().splitlines()} if OUT.exists() else set()
    with OUT.open("a") as fh:
        for case in cases:
            if case["name"] in done:
                continue
            t0 = time.time()
            expected, cand = mapped_atoms(case["smiles"])
            x = fm.analyze(case["smiles"])
            d = analyze_dft(xyz=x.xyz, charge=x.charge, basis=basis, cubes=False)
            kind = case["descriptor"]
            sx = x.sites.set_index("index").loc[sorted(cand)]
            sd = d.sites.set_index("index").loc[sorted(cand)]
            rec = {
                "name": case["name"], "reaction": case["reaction"], "descriptor": kind,
                "xtb_hit": int(sx[kind].idxmax()) in expected, "dft_hit": int(sd[kind].idxmax()) in expected,
                "spearman": float(spearmanr(sx[kind], sd[kind])[0]) if len(cand) > 2 else float("nan"),
                "same_top": int(sx[kind].idxmax()) == int(sd[kind].idxmax()) or
                            (int(sx[kind].idxmax()) in expected and int(sd[kind].idxmax()) in expected),
                "seconds": round(time.time() - t0, 1),
            }
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(rec, flush=True)
    recs = [json.loads(x) for x in OUT.read_text().splitlines()]
    n = len(recs)
    rho = np.nanmedian([r["spearman"] for r in recs])
    lines = [
        f"# DFT validation (PySCF B3LYP/{basis}, Hirshfeld) on {n} textbook cases",
        "",
        "| | Top-1 hits |",
        "|---|---|",
        f"| DFT Hirshfeld Fukui | {sum(r['dft_hit'] for r in recs)}/{n} |",
        f"| GFN1-xTB Fukui (FukuiMap default) | {sum(r['xtb_hit'] for r in recs)}/{n} |",
        "",
        f"Median Spearman ρ (xTB vs DFT ranking of candidate sites): {rho:.2f}",
        f"Same predicted site (or both an observed site): {sum(r['same_top'] for r in recs)}/{n}",
        f"Median DFT time per molecule: {np.median([r['seconds'] for r in recs]):.0f} s",
        "",
        "DFT misses: " + (", ".join(r["name"] for r in recs if not r["dft_hit"]) or "none"),
        "xTB misses: " + (", ".join(r["name"] for r in recs if not r["xtb_hit"]) or "none"),
    ]
    (HERE / "DFT_VALIDATION.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
