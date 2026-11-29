"""xtb workflow: molecule in, reactivity map out (optionally conformer-averaged)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from rdkit import Chem

from . import descriptors as D
from . import geometry as G
from .results import CORE_KINDS, KIND_INFO, FukuiResult, Kind, build_result
from .xtb import run_xtb, xtb_version

__all__ = ["CORE_KINDS", "KIND_INFO", "FukuiResult", "Kind", "analyze", "boltzmann_weights"]

KCAL_PER_HARTREE = 627.509474
R_KCAL = 1.987204e-3  # kcal/(mol K)


def _ion_uhf(parent_uhf: int) -> int:
    return parent_uhf + 1 if parent_uhf == 0 else parent_uhf - 1


def boltzmann_weights(energies_hartree, temperature: float = 298.15) -> np.ndarray:
    e = (np.asarray(energies_hartree, float) - np.min(energies_hartree)) * KCAL_PER_HARTREE
    w = np.exp(-e / (R_KCAL * temperature))
    return w / w.sum()


def _three_points(xyz: str, charge: int, uhf: int, common: dict) -> dict:
    jobs = {
        "N": dict(charge=charge, uhf=uhf),
        "N+1": dict(charge=charge - 1, uhf=_ion_uhf(uhf)),
        "N-1": dict(charge=charge + 1, uhf=_ion_uhf(uhf)),
    }
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {k: pool.submit(run_xtb, xyz, **v, **common) for k, v in jobs.items()}
        return {k: f.result() for k, f in futures.items()}


def analyze(
    smiles: str | None = None,
    *,
    xyz: str | None = None,
    charge: int | None = None,
    solvent: str | None = None,
    gfn: int = 1,
    opt_gfn: int = 2,
    global_gfn: int = 2,
    optimize: bool | None = None,
    n_confs: int = 10,
    ensemble: int = 1,
    energy_window: float = 3.0,
    temperature: float = 298.15,
    seed: int = 42,
    condense_h: bool = True,
    threads: int = 1,
    xtb_bin: str | None = None,
    max_atoms: int = 200,
) -> FukuiResult:
    """Condensed Fukui indices, dual descriptor and global descriptors with GFN-xTB.

    Give either ``smiles`` (3D structure generated and xtb-optimised) or ``xyz``
    (e.g. your DFT-optimised geometry; used as-is by default).

    ``gfn``     Hamiltonian for the three single points (default GFN1: its CM5
                charges scored best on the regioselectivity benchmark).
    ``opt_gfn`` Hamiltonian for geometry optimisation (default GFN2).
    ``global_gfn`` Hamiltonian for the energies behind IP, EA, η and ω (default
                GFN2: MAE 0.31 eV vs experimental vertical IPs, GFN1: 1.21 eV;
                see benchmark/run_ip_validation.py).
    ``ensemble`` if > 1 (SMILES input only), that many RDKit conformers are
                xtb-optimised and the charges are Boltzmann-averaged over those
                within ``energy_window`` kcal/mol of the lowest.
    """
    if (smiles is None) == (xyz is None):
        raise ValueError("Give exactly one of smiles= or xyz=")

    if smiles is not None:
        base = G.mol_from_smiles(smiles)
        if charge is None:
            charge = Chem.GetFormalCharge(base)
        optimize = True if optimize is None else optimize
        if ensemble > 1:
            mols = G.embed_conformers(base, n_confs=max(ensemble, n_confs), seed=seed)[:ensemble]
        else:
            mols = [G.embed_lowest_conformer(base, n_confs=n_confs, seed=seed)]
        source = "smiles"
    else:
        charge = 0 if charge is None else charge
        mols = [G.mol_from_xyz(xyz, charge=charge)]
        optimize = False if optimize is None else optimize
        source = "xyz"

    mol0 = mols[0]
    n_atoms = mol0.GetNumAtoms()
    if n_atoms > max_atoms:
        raise ValueError(f"{n_atoms} atoms exceeds the limit of {max_atoms}")

    n_electrons = sum(a.GetAtomicNum() for a in mol0.GetAtoms()) - charge
    uhf = G.unpaired_electrons(mol0) if source == "smiles" else 0
    if (n_electrons - uhf) % 2:
        uhf = 1  # odd electron count -> doublet

    common = dict(gfn=gfn, solvent=solvent, xtb_bin=xtb_bin, threads=threads)

    # 1) geometries (+ energies used for Boltzmann weights)
    geoms: list[tuple[Chem.Mol, str, float | None]] = []
    for m in mols:
        xyz_i = G.mol_to_xyz(m)
        e_opt = None
        if optimize:
            opt = run_xtb(xyz_i, charge=charge, uhf=uhf, optimize=True, **{**common, "gfn": opt_gfn})
            xyz_i, e_opt = opt.optimized_xyz, opt.energy
            m = G.set_coordinates_from_xyz(m, xyz_i)
        geoms.append((m, xyz_i, e_opt))

    weights = np.array([1.0])
    if len(geoms) > 1:
        e = np.array([g[2] for g in geoms])
        order = np.argsort(e)
        geoms = [geoms[i] for i in order]
        e = e[order]
        keep = [0]
        for i in range(1, len(e)):  # drop duplicates (same energy within 0.05 kcal/mol)
            if (e[i] - e[keep[-1]]) * KCAL_PER_HARTREE > 0.05:
                keep.append(i)
        keep = [i for i in keep if (e[i] - e[0]) * KCAL_PER_HARTREE <= energy_window]
        geoms = [geoms[i] for i in keep]
        weights = boltzmann_weights(e[keep], temperature)

    # 2) three vertical single points per geometry (charges), plus energies at global_gfn
    runs = [_three_points(xyz_i, charge, uhf, common) for (_, xyz_i, _) in geoms]
    if global_gfn == gfn:
        eruns = runs
    else:
        eruns = [_three_points(xyz_i, charge, uhf, {**common, "gfn": global_gfn}) for (_, xyz_i, _) in geoms]

    def avg(key: str, attr: str, src=None) -> np.ndarray | float:
        return sum(w * getattr(r[key], attr) for w, r in zip(weights, src or runs))

    shift = D.XTB_IPEA_SHIFT_EV if global_gfn in (1, 2) else 0.0
    mol, xyz_best, _ = geoms[0]
    method = (f"GFN{gfn}-xTB single points ({'CM5' if gfn == 1 else 'Mulliken-type'} charges) on "
              + (f"GFN{opt_gfn}-xTB geometry" if optimize else "input geometry")
              + f", {solvent or 'gas phase'}"
              + (f"; global indices from GFN{global_gfn}-xTB energies" if global_gfn != gfn else ""))
    if len(geoms) > 1:
        method += f", Boltzmann-averaged over {len(geoms)} conformers"

    return build_result(
        mol,
        q_n=avg("N", "charges"), q_n_plus_1=avg("N+1", "charges"), q_n_minus_1=avg("N-1", "charges"),
        energies={k: float(avg(k, "energy", eruns)) for k in ("N", "N+1", "N-1")},
        charge=charge, multiplicity=uhf + 1, xyz=xyz_best, method=method,
        smiles=smiles.strip() if smiles else None,
        condense_h=condense_h, ip_ea_shift_eV=shift, homo_lumo_gap_eV=eruns[0]["N"].homo_lumo_gap,
        settings={
            "engine": "xtb", "gfn": gfn, "opt_gfn": opt_gfn, "global_gfn": global_gfn,
            "solvent": solvent, "optimize": optimize,
            "n_confs": n_confs, "seed": seed, "source": source, "ip_ea_shift_eV": shift,
            "conformers": len(geoms), "boltzmann_weights": [round(float(w), 4) for w in weights],
            "xtb_version": xtb_version(xtb_bin),
        },
    )
