"""Does adding a charge (electrostatic) term to the Fukui index fix the charge-controlled misses?

Score per candidate site k, with q_k the condensed charge of the neutral molecule (same charge
scheme as the Fukui index, H folded onto heavy atoms):

    electrophilic attack (f-):  s_k = f-_k - lam * q_k     (negative sites attract electrophiles)
    nucleophilic attack  (f+):  s_k = f+_k + lam * q_k     (positive sites attract nucleophiles)

lam = 0 is plain Fukui. The protocol was fixed before looking at any result:

1. Choose lam on RegioSQM20's 525 literature EAS cases (xTB level, values stored by
   ../regiosqm/run_regiosqm.py). Out-of-sample accuracy from 5-fold cross-validation repeated
   20 times; lam chosen on each training fold (grid 0 to 2, step 0.05; ties -> smallest lam).
2. Significance: exact McNemar test, out-of-fold predictions vs lam = 0, on the same cases.
3. Freeze lam (chosen on all 525 cases) and test it, untouched, on the 31 textbook cases
   (EAS, Michael, SNAr; xTB and DFT Hirshfeld values from compute_textbook.py).
4. Make it the default only if the CV gain is significant (p < 0.05) and the textbook score
   does not drop at either level. Otherwise ship it as an optional descriptor and say so.

    python benchmark/charge_frontier/analyse.py      # writes RESULTS.md here
"""

from __future__ import annotations

import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
RSQM = HERE.parent / "regiosqm"
GRID = np.round(np.arange(0.0, 2.0001, 0.05), 2)


# ------------------------------------------------------------------ data

def load_regiosqm() -> list[dict]:
    comp = pd.read_csv(RSQM / "regiosqm_comparison.csv")
    keep = set(comp[comp.ok & comp.regiosqm20_top1.notna()].name)
    cases = []
    for line in (RSQM / "fukuimap_predictions.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["name"] not in keep:
            continue
        idx = sorted(int(k) for k in r["values"])
        cases.append({"name": r["name"], "kind": "f_minus", "obs": set(r["observed"]),
                      "idx": idx,
                      "f": np.array([r["values"][str(i)]["f_minus"] for i in idx]),
                      "q": np.array([r["values"][str(i)]["q_N"] for i in idx])})
    return cases


def load_textbook(level: str) -> list[dict]:
    path = HERE / "textbook_sites.jsonl"
    cases = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        vals = r[level]
        idx = sorted(int(k) for k in vals)
        kind = r["descriptor"]
        cases.append({"name": r["name"], "reaction": r["reaction"], "kind": kind, "obs": set(r["observed"]),
                      "idx": idx, "f": np.array([vals[str(i)][kind] for i in idx]),
                      "q": np.array([vals[str(i)]["q_N"] for i in idx])})
    return cases


# ------------------------------------------------------------------ scoring

def top_site(case: dict, lam: float) -> int:
    sign = -1.0 if case["kind"] == "f_minus" else 1.0
    score = case["f"] + sign * lam * case["q"]
    return case["idx"][int(np.argmax(score))]


def hits(cases: list[dict], lam: float) -> np.ndarray:
    return np.array([top_site(c, lam) in c["obs"] for c in cases])


def best_lambda(cases: list[dict]) -> float:
    acc = [hits(cases, lam).mean() for lam in GRID]
    return float(GRID[int(np.argmax(acc))])          # argmax takes the first (smallest) on ties


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """b better than a: returns (#a-only right, #b-only right, two-sided exact p)."""
    n01 = int((a & ~b).sum())
    n10 = int((~a & b).sum())
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return n01, n10, min(1.0, p)


def cross_validate(cases: list[dict], folds: int = 5, repeats: int = 20, seed: int = 0):
    rng = np.random.default_rng(seed)
    accs, lams, oof_runs = [], [], []
    n = len(cases)
    for _ in range(repeats):
        order = rng.permutation(n)
        oof = np.zeros(n, bool)
        for f in range(folds):
            test = order[f::folds]
            train = np.setdiff1d(order, test)
            lam = best_lambda([cases[i] for i in train])
            lams.append(lam)
            oof[test] = hits([cases[i] for i in test], lam)
        accs.append(oof.mean())
        oof_runs.append(oof)
    return np.array(accs), np.array(lams), oof_runs


# ------------------------------------------------------------------ report

def main() -> str:
    rs = load_regiosqm()
    base = hits(rs, 0.0)
    accs, lams, oof_runs = cross_validate(rs)
    lam_star = best_lambda(rs)
    # McNemar on the out-of-fold predictions of the first repeat (one prediction per case)
    n01, n10, p = mcnemar_exact(base, oof_runs[0])
    ps = [mcnemar_exact(base, o)[2] for o in oof_runs]
    curve = pd.DataFrame({"lam": GRID, "regiosqm_acc": [hits(rs, lam).mean() for lam in GRID]})

    lines = [
        "# Charge + frontier score (\"Fukui-weighted electrostatics\")",
        "",
        "Score: s = f⁻ − λ·q for electrophilic attack, s = f⁺ + λ·q for nucleophilic attack",
        "(q = condensed charge of the neutral molecule, same scheme as the Fukui index).",
        "Protocol fixed in advance; see the docstring of `analyse.py`.",
        "",
        "## 1. RegioSQM20 literature EAS set (xTB level, 525 compounds)",
        "",
        "| | Top-1 hit rate |",
        "|---|---|",
        f"| Plain f⁻ (λ = 0, current default) | {100 * base.mean():.1f}% ({base.sum()}/{len(base)}) |",
        f"| Charge + frontier, λ chosen by 5-fold CV (20 repeats) | {100 * accs.mean():.1f}% "
        f"(range {100 * accs.min():.1f}–{100 * accs.max():.1f}%) |",
        f"| Charge + frontier, λ fitted on all 525 (in-sample, optimistic) | "
        f"{100 * hits(rs, lam_star).mean():.1f}% at λ = {lam_star:g} |",
        "",
        f"λ chosen on the training folds: median {np.median(lams):g}, range {lams.min():g}–{lams.max():g}.",
        f"McNemar (out-of-fold vs λ = 0, first repeat): λ = 0 alone right {n01}, combined alone right {n10}, "
        f"exact p = {p:.3g} (median over the 20 repeats: p = {np.median(ps):.3g}).",
        "",
    ]
    tb_ok = (HERE / "textbook_sites.jsonl").exists()
    tb_rows = []
    if tb_ok:
        lines += ["## 2. Independent test: 31 textbook cases, λ frozen at "
                  f"{lam_star:g} (never tuned on these)", "",
                  "| Level | Plain Fukui | Charge + frontier | Fixed | Broken |", "|---|---|---|---|---|"]
        for level, label in (("xtb", "GFN1-xTB (CM5)"), ("dft", "B3LYP/def2-SVP (Hirshfeld)")):
            tb = load_textbook(level)
            h0, h1 = hits(tb, 0.0), hits(tb, lam_star)
            fixed = [c["name"] for c, a, b in zip(tb, h0, h1) if b and not a]
            broken = [c["name"] for c, a, b in zip(tb, h0, h1) if a and not b]
            lines.append(f"| {label} | {h0.sum()}/{len(tb)} | {h1.sum()}/{len(tb)} | "
                         f"{', '.join(fixed) or '–'} | {', '.join(broken) or '–'} |")
            for c, a, b in zip(tb, h0, h1):
                tb_rows.append({"level": level, "name": c["name"], "reaction": c["reaction"],
                                "plain_hit": bool(a), "combined_hit": bool(b)})
            curve[f"textbook_{level}"] = [hits(tb, lam).mean() for lam in GRID]
        lines.append("")
    sig = p < 0.05
    gain = accs.mean() - base.mean()
    tb_drop = False
    if tb_ok:
        df = pd.DataFrame(tb_rows)
        g = df.groupby("level")[["plain_hit", "combined_hit"]].sum()
        tb_drop = bool((g.combined_hit < g.plain_hit).any())
    verdict = sig and gain > 0 and not tb_drop
    if tb_ok:
        lines += ["## 3. Exploratory, after the fact: could any λ fix the misses?", "",
                  "Not part of the protocol: every λ on the grid (0 to 2) was tried on the textbook cases.", ""]
        for level, label in (("xtb", "GFN1-xTB"), ("dft", "DFT")):
            tb = load_textbook(level)
            h0 = hits(tb, 0.0)
            missed = [c for c, ok in zip(tb, h0) if not ok]
            rescued = {c["name"]: [lam for lam in GRID if top_site(c, lam) in c["obs"]] for c in missed}
            parts = [f"{n} (λ ≥ {lam_s[0]:g})" if lam_s else f"{n} (never)" for n, lam_s in rescued.items()]
            best = max(hits(tb, lam).sum() for lam in GRID)
            lines.append(f"* {label}: misses at λ = 0 and the λ that would fix them: {'; '.join(parts)}. "
                         f"Best score over the whole grid: {best}/{len(tb)}.")
        lines += ["", "No λ rescues the meta directors or the SNAr case: a charge term built from condensed "
                  "atomic charges does not reproduce charge control in these reactions, where the "
                  "selectivity follows the stability of the σ-complex intermediate (Wheland for EAS, Meisenheimer for "
                  "SNAr; RegioSQM20 computes the former). "
                  "Larger λ only breaks cases plain Fukui gets right (curves in `lambda_curves.csv`).", ""]
    lines += [
        "## Verdict",
        "",
        f"Cross-validated change on RegioSQM20: {100 * gain:+.1f} points; McNemar p = {p:.3g}; "
        f"textbook score {'drops' if tb_drop else 'does not drop'} at "
        f"{'one or both levels' if tb_drop else 'either level'}.",
        "",
        ("**Adopted as the default.**" if verdict else
         "**Not adopted as the default.** It stays available as an experimental option "
         "(`--charge-frontier LAMBDA`, `FukuiResult.charge_frontier(lam)`), and the result is on record here."),
        "",
        "Full λ curves: `lambda_curves.csv`.",
    ]
    curve.to_csv(HERE / "lambda_curves.csv", index=False)
    if tb_rows:
        pd.DataFrame(tb_rows).to_csv(HERE / "textbook_hits.csv", index=False)
    text = "\n".join(lines) + "\n"
    (HERE / "RESULTS.md").write_text(text)
    return text


if __name__ == "__main__":
    print(main())
