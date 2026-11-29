"""Head-to-head benchmark against RegioSQM20 on its own literature EAS set.

Data: 535 heteroaromatic compounds with experimentally observed sites of
electrophilic aromatic substitution (halogenation), from
https://github.com/jensengroup/SI_RegioSQM20 (MIT licence, see
LICENSE_RegioSQM20_data). Atom indices refer to the SMILES atom order.

Metric (identical for both methods): the single top-ranked aromatic C–H
carbon is one of the experimentally observed sites.

* FukuiMap: highest condensed f⁻ (also reported: most negative dual descriptor).
* RegioSQM20: protonated site with the lowest free energy for the input
  tautomer (t0), parsed from the published RegioSQM20 output file.

Usage:
    python benchmark/regiosqm/run_regiosqm.py run      # compute (resumable)
    python benchmark/regiosqm/run_regiosqm.py report   # summary tables
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from rdkit import Chem

HERE = Path(__file__).parent
DATA = HERE / "regiosqm20_compounds.smiles"
RSQM_RESULT = HERE / "regiosqm20_compounds.result"
OUT = HERE / "fukuimap_predictions.jsonl"

CANDIDATE = Chem.MolFromSmarts("[c;H1,$([C;R;H1]=[C,N;R])]")


def load_cases() -> list[dict]:
    cases = []
    for line in DATA.read_text().splitlines():
        if not line.strip():
            continue
        name, smiles, sites = line.split()
        cases.append({"name": name, "smiles": smiles, "observed": [int(s) for s in sites.split(",")]})
    return cases


def candidates(smiles: str) -> list[int]:
    mol = Chem.MolFromSmiles(smiles)
    return sorted({m[0] for m in mol.GetSubstructMatches(CANDIDATE)})


def compute(case: dict, settings: dict) -> dict:
    import fukuimap as fm  # imported in the worker

    t0 = time.time()
    try:
        res = fm.analyze(case["smiles"], **settings)
    except Exception as exc:
        return {**case, "error": str(exc)[:300]}
    cand = candidates(case["smiles"])
    sites = res.sites.set_index("index")
    rows = {int(i): {k: round(float(sites.loc[i, k]), 5) for k in ("f_minus", "f_zero", "dual", "q_N")}
            for i in cand if i in sites.index}
    return {**case, "candidates": cand, "values": rows, "seconds": round(time.time() - t0, 2)}


def run(workers: int, settings: dict) -> None:
    done = set()
    if OUT.exists():
        done = {json.loads(line)["name"] for line in OUT.read_text().splitlines() if line.strip()}
    todo = [c for c in load_cases() if c["name"] not in done]
    print(f"{len(done)} done, {len(todo)} to go", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool, OUT.open("a") as fh:
        futures = [pool.submit(compute, c, settings) for c in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if i % 25 == 0:
                print(f"  {len(done) + i}/{len(done) + len(todo)}", flush=True)


def regiosqm_top1() -> dict[str, dict]:
    """Per compound: RegioSQM20 top site for tautomer t0 and the final verdict."""
    out: dict[str, dict] = {}
    block_name, best = None, None
    for line in RSQM_RESULT.read_text().splitlines():
        m = re.match(r"^(comp\d+)_t(\d+) ", line)
        if m:
            block_name = m.group(1) if m.group(2) == "0" else None
            best = None
            continue
        if block_name and re.match(r"^\d+> ", line):
            parts = line.split()
            site, energy = int(parts[3]), float(parts[4])
            if best is None or energy < best[1]:
                best = (site, energy)
                out.setdefault(block_name, {})["top_site"] = site
        m = re.match(r"^FINAL SUMMARY: (comp\d+) (comp_\w+)", line)
        if m:
            out.setdefault(m.group(1), {})["verdict"] = m.group(2).replace("comp_", "")
    return out


def report() -> str:
    recs = [json.loads(line) for line in OUT.read_text().splitlines() if line.strip()]
    rsqm = regiosqm_top1()
    rows = []
    for r in recs:
        if "error" in r or not r.get("values"):
            rows.append({"name": r["name"], "ok": False})
            continue
        vals = {int(k): v for k, v in r["values"].items()}
        obs = set(r["observed"])
        top_fm = max(vals, key=lambda i: vals[i]["f_minus"])
        top_dual = min(vals, key=lambda i: vals[i]["dual"])
        rs = rsqm.get(r["name"], {})
        rows.append({
            "name": r["name"], "ok": True, "n_cand": len(vals), "n_obs": len(obs & set(vals)),
            "fukuimap_f_minus": top_fm in obs,
            "fukuimap_dual": top_dual in obs,
            "regiosqm20_top1": rs.get("top_site") in obs if "top_site" in rs else None,
            "regiosqm20_verdict": rs.get("verdict"),
            "chance": len(obs & set(vals)) / len(vals),
            "heavy_atoms": Chem.MolFromSmiles(r["smiles"]).GetNumHeavyAtoms(),
            "seconds": r.get("seconds"),
        })
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "regiosqm_comparison.csv", index=False)
    ok = df[df.ok]
    both = ok[ok.regiosqm20_top1.notna()]
    pct = lambda s: f"{int(s.sum())}/{len(s)} ({100 * s.mean():.1f}%)"  # noqa: E731
    v = ok.regiosqm20_verdict.value_counts()
    lines = [
        f"Compounds: {len(df)} | computed: {len(ok)} | failed: {len(df) - len(ok)}",
        "",
        "| Method (top-1 site is an observed site) | Hit rate |",
        "|---|---|",
        f"| FukuiMap f⁻ (GFN1 // GFN2, default) | {pct(both.fukuimap_f_minus.astype(bool))} |",
        f"| FukuiMap dual descriptor (most negative) | {pct(both.fukuimap_dual.astype(bool))} |",
        f"| RegioSQM20, input tautomer (proton affinities) | {pct(both.regiosqm20_top1.astype(bool))} |",
        f"| Random choice among aromatic C–H | {100 * both.chance.mean():.1f}% |",
        "",
        f"RegioSQM20's own verdicts on this set (with tautomers): correct {v.get('corr', 0)}, "
        f"semi {v.get('semi', 0)}, fail {v.get('fail', 0)}",
        f"Agreement FukuiMap vs RegioSQM20 (both right or both wrong): "
        f"{100 * (both.fukuimap_f_minus == both.regiosqm20_top1).mean():.1f}%",
        f"Median FukuiMap time per molecule: {ok.seconds.median():.1f} s",
    ]
    text = "\n".join(lines)
    (HERE / "RESULTS.md").write_text("# FukuiMap vs RegioSQM20\n\n" + text + "\n")
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "report"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--confs", type=int, default=5)
    args = ap.parse_args()
    if args.mode == "run":
        run(args.workers, dict(n_confs=args.confs))
    print(report())


if __name__ == "__main__":
    sys.exit(main())
