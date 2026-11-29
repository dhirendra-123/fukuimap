"""Regioselectivity benchmark for fukuimap.

Each case in ``cases.csv`` is an atom-mapped SMILES:
  * map number 1  -> experimentally observed site(s)
  * map number 2  -> other plausible (candidate) sites
The descriptor named in the ``descriptor`` column is ranked over all mapped
atoms; a case is a hit when the top-ranked candidate is an observed site.

Usage:  python benchmark/run_benchmark.py            (all settings)
        python benchmark/run_benchmark.py --quick    (default setting only)
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import pandas as pd
from rdkit import Chem

import fukuimap as fm

HERE = Path(__file__).parent

SETTINGS = {
    "GFN1 charges // GFN2 geometry, gas, H condensed (default)": dict(gfn=1, opt_gfn=2, solvent=None),
    "GFN1 charges // GFN2 geometry, water (ALPB)": dict(gfn=1, opt_gfn=2, solvent="water"),
    "GFN1 charges // GFN1 geometry, gas": dict(gfn=1, opt_gfn=1, solvent=None),
    "GFN1 charges // GFN2 geometry, raw atoms (no H condensing)": dict(gfn=1, opt_gfn=2, condense_h=False),
    "GFN2 charges // GFN2 geometry, gas": dict(gfn=2, opt_gfn=2, solvent=None),
    "GFN2 charges // GFN2 geometry, water (ALPB)": dict(gfn=2, opt_gfn=2, solvent="water"),
    "GFN2 charges // GFN2 geometry, raw atoms": dict(gfn=2, opt_gfn=2, condense_h=False),
}


def mapped_atoms(smiles: str) -> tuple[set[int], set[int]]:
    mol = Chem.MolFromSmiles(smiles)
    expected = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomMapNum() == 1}
    candidates = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomMapNum() > 0}
    return expected, candidates


def run_case(case: dict, setting: dict) -> dict:
    expected, candidates = mapped_atoms(case["smiles"])
    res = fm.analyze(case["smiles"], **setting)
    kind = case["descriptor"]
    sites = res.sites[res.sites["index"].isin(candidates)].sort_values(kind, ascending=False)
    top = sites.iloc[0]
    best_right = sites[sites["index"].isin(expected)][kind].max()
    best_wrong = sites[~sites["index"].isin(expected)][kind].max()
    return {
        "name": case["name"],
        "reaction": case["reaction"],
        "descriptor": kind,
        "top_site": top["atom"],
        "top_value": round(float(top[kind]), 4),
        # > 0: an observed site beats every other candidate by this much
        "margin": round(float(best_right - best_wrong), 4),
        "hit": int(top["index"]) in expected,
        "chance": len(expected) / len(candidates),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="only the default setting")
    args = ap.parse_args()

    cases = list(csv.DictReader(open(HERE / "cases.csv")))
    settings = dict(list(SETTINGS.items())[:1]) if args.quick else SETTINGS
    rows = []
    t0 = time.time()
    for label, setting in settings.items():
        for case in cases:
            try:
                r = run_case(case, setting)
            except Exception as exc:  # keep going, record the failure
                r = {"name": case["name"], "reaction": case["reaction"], "hit": False,
                     "top_site": f"ERROR: {exc}", "chance": float("nan")}
            r["setting"] = label
            rows.append(r)
            print(f"[{label}] {case['name']:<30} {'HIT ' if r['hit'] else 'miss'} {r['top_site']}")
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "results.csv", index=False)

    # Summary table (markdown)
    out = ["| Setting | EAS (f⁻) | Michael (f⁺) | SNAr (f⁺) | **All** | Chance level |",
           "|---|---|---|---|---|---|"]
    for label in settings:
        d = df[df.setting == label]
        cell = lambda s: f"{int(s.hit.sum())}/{len(s)}"  # noqa: E731
        out.append(
            f"| {label} | {cell(d[d.reaction == 'EAS'])} | {cell(d[d.reaction == 'Michael'])} | "
            f"{cell(d[d.reaction == 'SNAr'])} | **{cell(d)} ({100 * d.hit.mean():.0f}%)** | "
            f"{100 * d.chance.mean():.0f}% |"
        )
    default = df[df.setting == list(settings)[0]]
    misses = default[~default.hit]
    fragile = default[default.hit & (default.margin < 0.01)]
    out += ["", "Misses with the default setting: "
            + (", ".join(f"{n} (predicted {s})" for n, s in zip(misses.name, misses.top_site)) or "none")]
    out += ["", "Hits decided by a margin below 0.01 (treat as fragile): "
            + (", ".join(f"{n} ({m:.3f})" for n, m in zip(fragile.name, fragile.margin)) or "none")]
    out += ["", f"_{len(cases)} cases, xtb {fm.pipeline.xtb_version()}, runtime {time.time() - t0:.0f} s_"]
    (HERE / "RESULTS.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
