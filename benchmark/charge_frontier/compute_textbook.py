"""Per-site values (charge of the neutral, f+, f-) for the 31 textbook cases, at the
FukuiMap default xTB level and at B3LYP/def2-SVP Hirshfeld (PySCF) on the same
GFN2-xTB geometry. Input for analyse.py. Resumable; ~40 min on 2 cores.

    python benchmark/charge_frontier/compute_textbook.py
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
OUT = HERE / "textbook_sites.jsonl"


def site_values(res, cand):
    s = res.sites.set_index("index")
    keys = [k for k in ("q_N", "f_plus", "f_minus") if k in s.columns]
    return {int(i): {k: round(float(s.loc[i, k]), 6) for k in keys} for i in sorted(cand)}


def main() -> None:
    from run_benchmark import mapped_atoms

    import fukuimap as fm
    from fukuimap.dft_pyscf import analyze_dft

    cases = list(csv.DictReader(open(HERE.parent / "cases.csv")))
    done = {json.loads(x)["name"] for x in OUT.read_text().splitlines()} if OUT.exists() else set()
    with OUT.open("a") as fh:
        for case in cases:
            if case["name"] in done:
                continue
            t0 = time.time()
            expected, cand = mapped_atoms(case["smiles"])
            x = fm.analyze(case["smiles"])
            d = analyze_dft(xyz=x.xyz, charge=x.charge, basis="def2-svp", cubes=False)
            rec = {"name": case["name"], "reaction": case["reaction"], "descriptor": case["descriptor"],
                   "observed": sorted(expected), "xtb": site_values(x, cand), "dft": site_values(d, cand),
                   "seconds": round(time.time() - t0, 1)}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(case["name"], rec["seconds"], flush=True)


if __name__ == "__main__":
    main()
