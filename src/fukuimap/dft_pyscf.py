"""Free DFT-level Fukui functions with PySCF (no ORCA license needed).

* Three vertical Kohn–Sham calculations (N, N+1, N−1) at one geometry.
* Hirshfeld charges and spin populations, implemented here: the promolecule is
  the superposition of PySCF's spherically averaged free-atom densities (the
  same ones used for its ``atom`` initial guess), identical for all three
  charge states so the differences are consistent.
* Real-space Fukui functions f⁺(r), f⁻(r) and Δf(r) on a grid, written as
  Gaussian cube files for isosurface plots.

Intended for small and medium molecules (≲ 40 atoms with def2-SVP on a laptop).
For production work run the same protocol in ORCA (``fukuimap orca-inputs``).
"""

from __future__ import annotations

import io
import time

import numpy as np

from . import geometry as G
from .results import FukuiResult, build_result

__all__ = ["DIELECTRIC", "XC_ALIASES", "analyze_dft", "hirshfeld_populations", "write_cube"]

BOHR = 0.52917721092

#: Static dielectric constants for PySCF's PCM (IEF-PCM / C-PCM).
DIELECTRIC = {
    "water": 78.3553, "methanol": 32.613, "ethanol": 24.852, "acetonitrile": 35.688,
    "dmso": 46.826, "dmf": 37.219, "acetone": 20.493, "thf": 7.4257, "ch2cl2": 8.93,
    "chcl3": 4.7113, "toluene": 2.3741, "benzene": 2.2706, "hexane": 1.8819,
}


def _require_pyscf():
    try:
        import pyscf  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise ImportError("The DFT engine needs PySCF:  pip install pyscf") from exc


def _promolecule_blocks(mol) -> list[tuple[slice, np.ndarray]]:
    """(AO slice, free-atom density matrix) for every atom."""
    from pyscf.scf import hf

    dm_atoms = hf.init_guess_by_atom(mol)  # block-diagonal superposition of atomic densities
    blocks = []
    for ia in range(mol.natm):
        p0, p1 = mol.aoslice_by_atom()[ia, 2:4]
        blocks.append((slice(p0, p1), dm_atoms[p0:p1, p0:p1]))
    return blocks


def hirshfeld_populations(mol, dms: list[np.ndarray], grids, blocks=None, block_size: int = 4000):
    """Hirshfeld-integrated electron populations for one or more density matrices.

    Returns an array (n_dm, n_atoms) of atomic electron populations N_A.
    """
    from pyscf.dft import numint

    blocks = blocks or _promolecule_blocks(mol)
    pops = np.zeros((len(dms), mol.natm))
    coords, weights = grids.coords, grids.weights
    for start in range(0, len(weights), block_size):
        c = coords[start:start + block_size]
        w = weights[start:start + block_size]
        ao = numint.eval_ao(mol, c)
        rho_free = np.empty((mol.natm, len(w)))
        for ia, (sl, dm_a) in enumerate(blocks):
            a = ao[:, sl]
            rho_free[ia] = np.einsum("gi,ij,gj->g", a, dm_a, a, optimize=True)
        rho_pro = rho_free.sum(axis=0)
        share = np.divide(rho_free, rho_pro, out=np.zeros_like(rho_free), where=rho_pro > 1e-14)
        for k, dm in enumerate(dms):
            rho = numint.eval_rho(mol, ao, dm)
            pops[k] += share @ (rho * w)
    return pops


def write_cube(mol, field: np.ndarray, origin: np.ndarray, spacing: float, shape, comment: str) -> str:
    """Gaussian cube text (compact 4-significant-digit values)."""
    out = io.StringIO()
    out.write(f"FukuiMap cube\n{comment}\n")
    out.write(f"{mol.natm:5d}{origin[0]:12.6f}{origin[1]:12.6f}{origin[2]:12.6f}\n")
    for axis in range(3):
        vec = [0.0, 0.0, 0.0]
        vec[axis] = spacing
        out.write(f"{shape[axis]:5d}{vec[0]:12.6f}{vec[1]:12.6f}{vec[2]:12.6f}\n")
    for ia in range(mol.natm):
        x, y, z = mol.atom_coord(ia)
        out.write(f"{mol.atom_charge(ia):5d}{0.0:12.6f}{x:12.6f}{y:12.6f}{z:12.6f}\n")
    flat = field.reshape(shape[0], shape[1], shape[2])
    for ix in range(shape[0]):
        for iy in range(shape[1]):
            row = flat[ix, iy]
            for s in range(0, len(row), 6):
                out.write(" ".join(f"{v: .3e}" for v in row[s:s + 6]) + "\n")
    return out.getvalue()


def _density_on_grid(mol, dms: list[np.ndarray], spacing_bohr: float, margin_bohr: float):
    from pyscf.dft import numint

    xyz = mol.atom_coords()
    lo, hi = xyz.min(axis=0) - margin_bohr, xyz.max(axis=0) + margin_bohr
    shape = np.ceil((hi - lo) / spacing_bohr).astype(int) + 1
    axes = [lo[i] + spacing_bohr * np.arange(shape[i]) for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    rhos = np.zeros((len(dms), len(grid)))
    for start in range(0, len(grid), 8000):
        ao = numint.eval_ao(mol, grid[start:start + 8000])
        for k, dm in enumerate(dms):
            rhos[k, start:start + 8000] = numint.eval_rho(mol, ao, dm)
    return rhos, lo, shape


#: Functional aliases. "B3LYP" means ORCA's definition (VWN5 local correlation);
#: PySCF's own "b3lyp" string may follow Gaussian (VWN3), which shifts total energies.
#: Use "b3lyp_g" for the Gaussian variant.
XC_ALIASES = {"b3lyp": "b3lyp5", "b3lyp_g": "b3lypg"}


def _run_scf(mol, functional: str, solvent: str | None, density_fit: bool, verbose: int):
    from pyscf import dft

    mf = dft.RKS(mol) if mol.spin == 0 else dft.UKS(mol)
    mf.xc = XC_ALIASES.get(functional.lower(), functional)
    mf.verbose = verbose
    mf.conv_tol = 1e-9
    mf.max_cycle = 200
    if density_fit:
        mf = mf.density_fit()
    if solvent:
        eps = DIELECTRIC.get(solvent.lower())
        if eps is None:
            raise ValueError(f"Unknown solvent {solvent!r}; choose from {sorted(DIELECTRIC)}")
        mf = mf.PCM()
        mf.with_solvent.method = "C-PCM"
        mf.with_solvent.eps = eps
    e = mf.kernel()
    if not mf.converged:  # second-order fallback
        mf = mf.newton()
        e = mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"SCF did not converge (charge {mol.charge}, 2S={mol.spin})")
    dm = mf.make_rdm1()
    if dm.ndim == 3:  # UKS: (alpha, beta)
        return e, dm[0] + dm[1], dm[0] - dm[1], mf
    return e, dm, None, mf


def _dft_on_geometry(mol_rd, charge: int, *, functional: str, basis: str, solvent: str | None,
                     grid_level: int, density_fit: bool, cubes: bool, cube_spacing: float,
                     cube_margin: float, verbose: int) -> dict:
    """Three vertical DFT single points and Hirshfeld analysis on one geometry."""
    from pyscf import dft, gto

    atom_spec = [(a.GetSymbol(), tuple(mol_rd.GetConformer().GetAtomPosition(i)))
                 for i, a in enumerate(mol_rd.GetAtoms())]
    n_el = sum(a.GetAtomicNum() for a in mol_rd.GetAtoms()) - charge
    spin0 = n_el % 2
    ion_spin = 1 if spin0 == 0 else 0

    def build(q, s):
        return gto.M(atom=atom_spec, unit="Angstrom", basis=basis, charge=q, spin=s, verbose=0)

    mols = {"N": build(charge, spin0), "N+1": build(charge - 1, ion_spin), "N-1": build(charge + 1, ion_spin)}
    res = {k: _run_scf(m, functional, solvent, density_fit, verbose) for k, m in mols.items()}

    mol0 = mols["N"]
    grids = dft.gen_grid.Grids(mol0)
    grids.level = grid_level
    grids.build()
    blocks = _promolecule_blocks(mol0)
    dms = [res["N"][1], res["N+1"][1], res["N-1"][1]]
    spin_dms = [res[k][2] for k in ("N+1", "N-1") if res[k][2] is not None]
    pops = hirshfeld_populations(mol0, dms + spin_dms, grids, blocks)
    z = mol0.atom_charges().astype(float)
    # Small numerical integration error is spread evenly so that charges sum exactly.
    q = []
    for k, n_target in enumerate([n_el, n_el + 1, n_el - 1]):
        p = pops[k] + (n_target - pops[k].sum()) / mol0.natm
        q.append(z - p)
    spins = {}
    si = 3
    for k in ("N+1", "N-1"):
        if res[k][2] is not None:
            spins[k] = pops[si]
            si += 1

    cube_text: dict[str, str] = {}
    if cubes:
        rhos, origin, shape = _density_on_grid(mol0, dms, cube_spacing, cube_margin)
        f_plus, f_minus = rhos[1] - rhos[0], rhos[0] - rhos[2]
        for name, fld in (("f_plus", f_plus), ("f_minus", f_minus), ("dual", f_plus - f_minus)):
            cube_text[name] = write_cube(mol0, fld, origin, cube_spacing, shape, f"{name} (e/bohr^3)")

    homo_lumo = None
    mf0 = res["N"][3]
    if spin0 == 0:
        occ = mf0.mo_occ > 0
        homo_lumo = float((mf0.mo_energy[~occ].min() - mf0.mo_energy[occ].max()) * 27.211386)
    return {"q": q, "spins": spins, "energies": {k: float(res[k][0]) for k in res}, "cubes": cube_text,
            "homo_lumo": homo_lumo, "spin0": spin0}


def analyze_dft(
    smiles: str | None = None,
    *,
    xyz: str | None = None,
    charge: int | None = None,
    functional: str = "b3lyp",
    basis: str = "def2-svp",
    solvent: str | None = None,
    grid_level: int = 3,
    density_fit: bool = True,
    cubes: bool = True,
    cube_spacing: float = 0.35,
    cube_margin: float = 3.5,
    condense_h: bool = True,
    max_atoms: int = 60,
    ensemble: int = 1,
    conformers: str = "rdkit",
    crest_quick: bool = True,
    energy_window: float = 3.0,
    temperature: float = 298.15,
    threads: int = 1,
    crest_bin: str | None = None,
    verbose: int = 0,
) -> FukuiResult:
    """DFT Fukui functions with Hirshfeld charges (PySCF).

    SMILES input is first optimised with GFN2-xTB (if xtb is available,
    otherwise MMFF); XYZ input is used as given.

    Conformer averaging: with ``ensemble > 1`` (or ``conformers="crest"``) the
    conformers come from the xtb pipeline (RDKit or CREST), the DFT single
    points run on each, and the charges and energies are Boltzmann-averaged
    with weights from the DFT energies of the neutral molecule. Cube files are
    those of the lowest conformer.
    """
    _require_pyscf()
    from pyscf import lib

    if (smiles is None) == (xyz is None):
        raise ValueError("Give exactly one of smiles= or xyz=")
    t0 = time.time()
    use_ensemble = ensemble > 1 or conformers == "crest"
    search: dict = {}
    if use_ensemble and xyz is not None and conformers == "rdkit":
        raise ValueError("A conformer ensemble from an XYZ start needs conformers='crest' (or give a SMILES)")
    if use_ensemble:
        from .pipeline import KCAL_PER_HARTREE, boltzmann_weights, prepare_geometries
        from .xtb import ALPB_SOLVENTS
        prep = prepare_geometries(smiles, xyz=xyz, charge=charge, ensemble=ensemble, conformers=conformers,
                                  crest_quick=crest_quick, energy_window=energy_window,
                                  temperature=temperature, threads=threads, crest_bin=crest_bin,
                                  solvent=solvent if solvent in ALPB_SOLVENTS else None)
        charge = prep.charge
        geoms = [g[0] for g in prep.geoms]
        geom_note = prep.note
        search = {**prep.search, "xtb_conformers": len(geoms)}
    elif smiles is not None:
        try:
            from .pipeline import analyze
            pre = analyze(smiles, condense_h=False)
            geoms, charge = [pre.mol], pre.charge if charge is None else charge
            geom_note = "GFN2-xTB geometry"
        except Exception:
            from rdkit import Chem
            base = G.mol_from_smiles(smiles)
            charge = Chem.GetFormalCharge(base) if charge is None else charge
            geoms = [G.embed_lowest_conformer(base)]
            geom_note = "MMFF geometry"
    else:
        charge = 0 if charge is None else charge
        geoms = [G.mol_from_xyz(xyz, charge=charge)]
        geom_note = "input geometry"
    if geoms[0].GetNumAtoms() > max_atoms:
        raise ValueError(f"{geoms[0].GetNumAtoms()} atoms exceeds max_atoms={max_atoms} for the PySCF engine")

    opts = dict(functional=functional, basis=basis, solvent=solvent, grid_level=grid_level,
                density_fit=density_fit, cube_spacing=cube_spacing, cube_margin=cube_margin, verbose=verbose)
    runs = [_dft_on_geometry(m, charge, cubes=cubes and i == 0 and not use_ensemble, **opts)
            for i, m in enumerate(geoms)]
    weights = np.array([1.0])
    if len(runs) > 1:
        e_n = np.array([r["energies"]["N"] for r in runs])
        order = np.argsort(e_n)
        runs, geoms, e_n = [runs[i] for i in order], [geoms[i] for i in order], e_n[order]
        keep = [i for i in range(len(e_n)) if (e_n[i] - e_n[0]) * KCAL_PER_HARTREE <= energy_window]
        runs, geoms = [runs[i] for i in keep], [geoms[i] for i in keep]
        weights = boltzmann_weights(e_n[keep], temperature)
    if use_ensemble and cubes:   # cube files of the lowest (DFT) conformer
        runs[0]["cubes"] = _dft_on_geometry(geoms[0], charge, cubes=True, **opts)["cubes"]

    def wavg(get):
        return sum(w * get(r) for w, r in zip(weights, runs))

    best = runs[0]
    spin0 = best["spin0"]
    q = [wavg(lambda r, k=k: r["q"][k]) for k in range(3)]
    spins = {k: wavg(lambda r, k=k: r["spins"][k]) for k in best["spins"]}
    mol_rd = geoms[0]
    method = (f"PySCF {functional.upper()}/{basis} (Hirshfeld charges) on {geom_note}"
              + (f", C-PCM({solvent})" if solvent else ", gas phase"))
    if len(runs) > 1:
        method += f", Boltzmann-averaged over {len(runs)} conformers (DFT energies)"
    return build_result(
        mol_rd, q_n=q[0], q_n_plus_1=q[1], q_n_minus_1=q[2],
        spin_n_plus_1=spins.get("N+1") if spin0 == 0 else None,
        spin_n_minus_1=spins.get("N-1") if spin0 == 0 else None,
        energies={k: float(wavg(lambda r, k=k: r["energies"][k])) for k in ("N", "N+1", "N-1")},
        charge=charge, multiplicity=spin0 + 1, xyz=G.mol_to_xyz(mol_rd), method=method,
        smiles=smiles.strip() if smiles else None, condense_h=condense_h,
        homo_lumo_gap_eV=best["homo_lumo"], cubes=best["cubes"],
        settings={"engine": "pyscf", "functional": functional, "basis": basis, "solvent": solvent,
                  "grid_level": grid_level, "density_fit": density_fit, "optimize": smiles is not None,
                  "conformers": len(runs), "boltzmann_weights": [round(float(w), 4) for w in weights],
                  "seconds": round(time.time() - t0, 1), "pyscf_threads": lib.num_threads(), **search},
    )
