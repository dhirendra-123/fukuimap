"""Command-line interface.

    fukuimap "SMILES"                          fast GFN-xTB map (default engine)
    fukuimap xtb "SMILES" --ensemble 10        same, Boltzmann-averaged over conformers
    fukuimap xtb "SMILES" --crest --ensemble 10   conformers from a CREST search (needs crest)
    fukuimap dft "SMILES" --basis def2-svp     DFT (PySCF) with Hirshfeld charges + cube files
    fukuimap orca-inputs "SMILES" -o job/      write ORCA inputs + run script for your cluster
    fukuimap orca neutral.out anion.out cation.out    DFT-level map from ORCA outputs
    fukuimap gaussian-inputs / qchem-inputs    same for Gaussian and Q-Chem
    fukuimap gaussian *.log  |  fukuimap qchem *.out  DFT-level map from Gaussian / Q-Chem outputs
    fukuimap batch molecules.csv -o results.csv       many molecules, one summary table

Every analysis command accepts --html report.html (interactive), --csv, --json, --svg.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__
from .crest import CRESTError, CRESTNotFoundError
from .results import KIND_INFO, FukuiResult
from .xtb import ALPB_SOLVENTS, XTBError, XTBNotFoundError

SUBCOMMANDS = ("xtb", "dft", "orca-inputs", "orca", "gaussian-inputs", "gaussian",
               "qchem-inputs", "qchem", "batch")
_LABEL = {"orca": "ORCA", "gaussian": "Gaussian", "qchem": "Q-Chem"}


def _add_outputs(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("outputs")
    g.add_argument("--html", type=Path, help="interactive report (self-contained HTML)")
    g.add_argument("--csv", type=Path, help="per-site table (CSV)")
    g.add_argument("--json", type=Path, help="everything as JSON")
    g.add_argument("--svg", type=Path, help="static 2D map (choose descriptor with --kind)")
    g.add_argument("--kind", choices=list(KIND_INFO), default="f_minus")
    g.add_argument("--save-xyz", type=Path, help="geometry used")
    g.add_argument("--top", type=int, default=3, help="sites listed per descriptor")
    g.add_argument("--no-condense-h", action="store_true", help="per atom, do not fold H onto parents")
    g.add_argument("--charge-frontier", type=float, metavar="LAMBDA",
                   help="experimental: also rank sites by f- - LAMBDA*q and f+ + LAMBDA*q "
                        "(not validated as better than plain Fukui; see benchmark/charge_frontier)")


def _add_crest(p: argparse.ArgumentParser, with_level: bool = True) -> None:
    g = p.add_argument_group("CREST conformer search (needs the crest program)")
    g.add_argument("--crest", action="store_true",
                   help="conformers from CREST instead of RDKit (with --ensemble 1: CREST global minimum)")
    g.add_argument("--crest-full", action="store_true", help="full CREST search instead of --quick (slower)")
    if with_level:
        g.add_argument("--crest-level", choices=("gfn2", "gfnff"), default="gfn2",
                       help="gfnff: faster search, conformers re-optimised with GFN2-xTB")
    g.add_argument("--crest-bin", help="path to the crest binary")
    g.add_argument("--ewin", type=float, default=3.0, help="energy window for conformers (kcal/mol)")


def _add_molecule(p: argparse.ArgumentParser) -> None:
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("smiles", nargs="?", help="SMILES string")
    src.add_argument("--xyz", type=Path, help="XYZ file (e.g. your DFT geometry)")
    p.add_argument("--charge", type=int, default=None, help="total charge (default: from SMILES, or 0)")


def build_parser(sub: str) -> argparse.ArgumentParser:
    if sub == "xtb":
        p = argparse.ArgumentParser(prog="fukuimap [xtb]", description="Fast reactivity map with GFN-xTB.")
        _add_molecule(p)
        p.add_argument("--solvent", choices=ALPB_SOLVENTS, help="ALPB implicit solvent")
        p.add_argument("--gfn", type=int, choices=(0, 1, 2), default=1, help="GFN level for charges")
        p.add_argument("--opt-gfn", type=int, choices=(0, 1, 2), default=2, help="GFN level for optimisation")
        p.add_argument("--optimize", action=argparse.BooleanOptionalAction, default=None,
                       help="optimise geometry (default: yes for SMILES, no for XYZ)")
        p.add_argument("--confs", type=int, default=10, help="RDKit conformers to pre-screen")
        p.add_argument("--ensemble", type=int, default=1,
                       help="Boltzmann-average over up to this many conformers")
        _add_crest(p)
        p.add_argument("--xtb", help="path to the xtb binary")
        p.add_argument("--threads", type=int, default=1)
        _add_outputs(p)
    elif sub == "dft":
        p = argparse.ArgumentParser(prog="fukuimap dft",
                                    description="DFT Fukui functions with PySCF (Hirshfeld charges, cube files).")
        _add_molecule(p)
        p.add_argument("--functional", default="b3lyp", help="XC functional (b3lyp = ORCA's VWN5 definition)")
        p.add_argument("--basis", default="def2-svp")
        p.add_argument("--solvent", help="C-PCM solvent (water, methanol, dmso, ...)")
        p.add_argument("--no-cubes", action="store_true", help="skip real-space cube files")
        p.add_argument("--cubes-dir", type=Path, help="also write f_plus/f_minus/dual .cube files here")
        p.add_argument("--ensemble", type=int, default=1,
                       help="Boltzmann-average DFT results over up to this many xtb conformers")
        _add_crest(p, with_level=False)
        p.add_argument("--threads", type=int, default=1, help="threads for xtb/CREST")
        _add_outputs(p)
    elif sub == "orca-inputs":
        p = argparse.ArgumentParser(prog="fukuimap orca-inputs",
                                    description="Write ORCA inputs (N, N+1, N-1 single points) and a run script.")
        _add_molecule(p)
        p.add_argument("-o", "--outdir", type=Path, required=True)
        p.add_argument("--multiplicity", type=int, default=1)
        p.add_argument("--method", default="B3LYP D3BJ def2-TZVP", help="single-point level")
        p.add_argument("--optimize", action="store_true", help="also write a neutral optimisation (opt.inp)")
        p.add_argument("--opt-method", default="B3LYP D3BJ def2-SVP", help="optimisation level")
        p.add_argument("--solvent", help="solvent name for CPCM/SMD")
        p.add_argument("--model", choices=("CPCM", "SMD"), default="CPCM")
        p.add_argument("--nprocs", type=int, default=4)
        p.add_argument("--maxcore", type=int, default=2000)
        p.add_argument("--no-chelpg", action="store_true", help="do not request CHELPG charges")
    elif sub in ("orca", "gaussian", "qchem"):
        label = _LABEL[sub]
        p = argparse.ArgumentParser(prog=f"fukuimap {sub}",
                                    description=f"DFT-level reactivity map from {label} outputs (any order).")
        p.add_argument("outputs", nargs="+", type=Path, help=f"{label} output files: parent + one or two ions")
        p.add_argument("--scheme", choices=("hirshfeld", "cm5", "mulliken", "loewdin", "chelpg", "mk"),
                       default="hirshfeld", help="charge scheme (default hirshfeld)")
        p.add_argument("--tolerance", type=float, default=1e-3,
                       help="max geometry deviation after superposition (Å)")
        _add_outputs(p)
    elif sub == "gaussian-inputs":
        p = argparse.ArgumentParser(prog="fukuimap gaussian-inputs",
                                    description="Write Gaussian inputs (N, N+1, N-1 single points) and a run script.")
        _add_molecule(p)
        p.add_argument("-o", "--outdir", type=Path, required=True)
        p.add_argument("--multiplicity", type=int, default=1)
        p.add_argument("--method", default="B3LYP/def2TZVP EmpiricalDispersion=GD3BJ",
                       help="functional/basis part of the route")
        p.add_argument("--optimize", action="store_true", help="also write a neutral optimisation (opt.gjf)")
        p.add_argument("--opt-method", default="B3LYP/def2SVP EmpiricalDispersion=GD3BJ")
        p.add_argument("--solvent", help="solvent name for scrf")
        p.add_argument("--model", choices=("SMD", "CPCM", "PCM"), default="SMD")
        p.add_argument("--nprocs", type=int, default=4)
        p.add_argument("--mem", default="8GB")
    elif sub == "qchem-inputs":
        p = argparse.ArgumentParser(prog="fukuimap qchem-inputs",
                                    description="Write Q-Chem inputs (N, N+1, N-1 single points) and a run script.")
        _add_molecule(p)
        p.add_argument("-o", "--outdir", type=Path, required=True)
        p.add_argument("--multiplicity", type=int, default=1)
        p.add_argument("--method", default="b3lyp")
        p.add_argument("--basis", default="def2-tzvp")
        p.add_argument("--dispersion", default="d3_bj", help="DFT_D value, or 'none'")
        p.add_argument("--solvent", help="solvent name")
        p.add_argument("--model", choices=("SMD", "PCM"), default="SMD")
        p.add_argument("--nprocs", type=int, default=4)
    elif sub == "batch":
        p = argparse.ArgumentParser(prog="fukuimap batch",
                                    description="Many molecules (CSV with a 'smiles' column, or .smi) -> one table.")
        p.add_argument("input", type=Path)
        p.add_argument("-o", "--output", type=Path, required=True, help="summary CSV")
        p.add_argument("--sites", type=Path, help="also write all per-site values (long CSV)")
        p.add_argument("--solvent", choices=ALPB_SOLVENTS)
        p.add_argument("--ensemble", type=int, default=1)
        p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    else:  # pragma: no cover
        raise ValueError(sub)
    p.add_argument("--version", action="version", version=f"fukuimap {__version__}")
    return p


def _emit(res: FukuiResult, args) -> None:
    print(res.summary(n=args.top))
    print()
    cols = ["atom", "n_H", "q_N"] + [k for k in KIND_INFO if k in res.available_kinds]
    print(res.sites[cols].to_string(index=False, float_format=lambda v: f"{v:7.3f}"))
    if args.charge_frontier is not None:
        cf = res.charge_frontier(args.charge_frontier)
        print(f"\nexperimental charge + frontier score, lambda = {args.charge_frontier:g}:")
        for col, label in (("cf_minus", "f- - lambda*q (electrophilic attack)"),
                           ("cf_plus", "f+ + lambda*q (nucleophilic attack)")):
            if col in cf and cf[col].notna().any():
                t = cf.sort_values(col, ascending=False).head(args.top)
                print(f" {label}: " + ", ".join(f"{a} ({v:.3f})" for a, v in zip(t.atom, t[col])))
    if args.csv:
        table = res.sites
        if args.charge_frontier is not None:
            cf = res.charge_frontier(args.charge_frontier)
            table = table.assign(**{c: cf[c] for c in ("cf_minus", "cf_plus") if c in cf})
        table.to_csv(args.csv, index=False)
    if args.json:
        args.json.write_text(json.dumps(res.to_dict(), indent=2, default=float))
    if args.svg:
        from .viz import draw_2d
        args.svg.write_text(draw_2d(res, args.kind))
    if args.save_xyz:
        args.save_xyz.write_text(res.xyz)
    if args.html:
        from .report import save_report
        save_report(res, args.html)
        print(f"\ninteractive report: {args.html}")


def _read_batch(path: Path) -> list[tuple[str, str]]:
    import csv
    if path.suffix.lower() in (".smi", ".txt"):
        out = []
        for i, line in enumerate(path.read_text().splitlines()):
            parts = line.split()
            if parts and not parts[0].startswith("#"):
                out.append((parts[1] if len(parts) > 1 else f"mol{i + 1}", parts[0]))
        return out
    rows = list(csv.DictReader(path.open()))
    key = next((k for k in rows[0] if k.lower() == "smiles"), None) if rows else None
    if key is None:
        raise ValueError("CSV needs a 'smiles' column")
    name_key = next((k for k in rows[0] if k.lower() in ("name", "id")), None)
    return [(r[name_key] if name_key else f"mol{i + 1}", r[key]) for i, r in enumerate(rows)]


def _batch_one(item: tuple[str, str], solvent, ensemble) -> dict:
    from .pipeline import analyze
    name, smi = item
    try:
        r = analyze(smi, solvent=solvent, ensemble=ensemble)
    except Exception as exc:
        return {"name": name, "smiles": smi, "error": str(exc).splitlines()[0][:200]}
    row = {"name": name, "smiles": smi, "error": ""}
    for kind in ("f_minus", "f_plus", "f_zero"):
        t = r.top(kind, 2)
        row[f"top_{kind}"] = t.atom.iloc[0]
        row[f"top_{kind}_value"] = round(float(t[kind].iloc[0]), 4)
        row[f"second_{kind}"] = t.atom.iloc[1] if len(t) > 1 else ""
    for k in ("IP_eV", "EA_eV", "hardness_eV", "electrophilicity_eV"):
        row[k] = round(r.global_descriptors.get(k, float("nan")), 3)
    row["_sites"] = r.sites.assign(name=name).to_dict(orient="records")
    return row


def _run_batch(args) -> int:
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    import pandas as pd
    items = _read_batch(args.input)
    print(f"{len(items)} molecules, {args.workers} workers")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
        rows = list(pool.map(_batch_one, items, [args.solvent] * len(items), [args.ensemble] * len(items)))
    sites = [s for r in rows for s in r.pop("_sites", [])]
    df = pd.DataFrame(rows)
    df.to_csv(args.output, index=False)
    if args.sites:
        pd.DataFrame(sites).to_csv(args.sites, index=False)
    n_err = int((df["error"] != "").sum())
    print(f"wrote {args.output} ({len(df) - n_err} ok, {n_err} failed)")
    return 0 if n_err < len(df) else 1


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    sub = argv[0] if argv and argv[0] in SUBCOMMANDS else "xtb"
    if argv and argv[0] in SUBCOMMANDS:
        argv = argv[1:]
    if sub == "xtb" and argv[:1] in (["-h"], ["--help"]):
        print(__doc__)
    args = build_parser(sub).parse_args(argv)
    try:
        if sub == "xtb":
            from .pipeline import analyze
            res = analyze(args.smiles, xyz=args.xyz.read_text() if args.xyz else None, charge=args.charge,
                          solvent=args.solvent, gfn=args.gfn, opt_gfn=args.opt_gfn, optimize=args.optimize,
                          n_confs=args.confs, ensemble=args.ensemble, condense_h=not args.no_condense_h,
                          threads=args.threads, xtb_bin=args.xtb,
                          conformers="crest" if args.crest else "rdkit", crest_level=args.crest_level,
                          crest_quick=not args.crest_full, crest_bin=args.crest_bin, energy_window=args.ewin)
            _emit(res, args)
        elif sub == "dft":
            from .dft_pyscf import analyze_dft
            res = analyze_dft(args.smiles, xyz=args.xyz.read_text() if args.xyz else None, charge=args.charge,
                              functional=args.functional, basis=args.basis, solvent=args.solvent,
                              cubes=not args.no_cubes, condense_h=not args.no_condense_h,
                              ensemble=args.ensemble, conformers="crest" if args.crest else "rdkit",
                              crest_quick=not args.crest_full, energy_window=args.ewin, threads=args.threads,
                              crest_bin=args.crest_bin)
            _emit(res, args)
            if args.cubes_dir and res.cubes:
                args.cubes_dir.mkdir(parents=True, exist_ok=True)
                for k, text in res.cubes.items():
                    (args.cubes_dir / f"{k}.cube").write_text(text)
                print(f"cube files: {args.cubes_dir}/")
        elif sub == "orca-inputs":
            from .orca import write_orca_inputs
            files = write_orca_inputs(
                args.outdir, smiles=args.smiles, xyz=args.xyz.read_text() if args.xyz else None,
                charge=args.charge, multiplicity=args.multiplicity, method=args.method,
                opt_method=args.opt_method, optimize=args.optimize, solvent=args.solvent,
                solvation_model=args.model, nprocs=args.nprocs, maxcore=args.maxcore, chelpg=not args.no_chelpg)
            print("wrote:\n  " + "\n  ".join(str(f) for f in files))
            print(f"\nnext: copy {args.outdir}/ to your cluster and run  bash run_fukui.sh")
        elif sub in ("orca", "gaussian", "qchem"):
            from .qmoutputs import from_outputs
            res = from_outputs(*args.outputs, scheme=args.scheme, program=sub,
                               condense_h=not args.no_condense_h, geometry_tolerance=args.tolerance)
            _emit(res, args)
        elif sub == "gaussian-inputs":
            from .gaussian import write_gaussian_inputs
            files = write_gaussian_inputs(
                args.outdir, smiles=args.smiles, xyz=args.xyz.read_text() if args.xyz else None,
                charge=args.charge, multiplicity=args.multiplicity, method=args.method,
                opt_method=args.opt_method, optimize=args.optimize, solvent=args.solvent,
                solvation_model=args.model, nprocs=args.nprocs, mem=args.mem)
            print("wrote:\n  " + "\n  ".join(str(f) for f in files))
            print(f"\nnext: copy {args.outdir}/ to your cluster and run  bash run_fukui.sh")
        elif sub == "qchem-inputs":
            from .qchem import write_qchem_inputs
            files = write_qchem_inputs(
                args.outdir, smiles=args.smiles, xyz=args.xyz.read_text() if args.xyz else None,
                charge=args.charge, multiplicity=args.multiplicity, method=args.method, basis=args.basis,
                dispersion=None if args.dispersion.lower() == "none" else args.dispersion,
                solvent=args.solvent, solvation_model=args.model, nprocs=args.nprocs)
            print("wrote:\n  " + "\n  ".join(str(f) for f in files))
            print(f"\nnext: copy {args.outdir}/ to your cluster and run  bash run_fukui.sh")
        elif sub == "batch":
            return _run_batch(args)
    except (ValueError, RuntimeError, ImportError, XTBError, XTBNotFoundError, CRESTError, CRESTNotFoundError,
            FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def entry() -> None:
    """Console-script entry point; exits quietly when piped into e.g. ``head``."""
    try:
        code = main()
        sys.stdout.flush()
    except BrokenPipeError:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        code = 0
    raise SystemExit(code)


if __name__ == "__main__":
    entry()
