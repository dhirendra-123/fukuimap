"""Molecule preparation: SMILES / XYZ input, 3D embedding, atom bookkeeping."""

from __future__ import annotations

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdDetermineBonds

__all__ = [
    "mol_from_smiles",
    "mol_from_xyz",
    "embed_lowest_conformer",
    "embed_conformers",
    "mol_to_xyz",
    "set_coordinates_from_xyz",
    "hydrogen_parents",
    "atom_labels",
    "unpaired_electrons",
]


def mol_from_smiles(smiles: str) -> Chem.Mol:
    """Parse SMILES and add explicit hydrogens. Raises ``ValueError`` on bad input."""
    if not smiles or not smiles.strip():
        raise ValueError("Empty SMILES")
    RDLogger.DisableLog("rdApp.*")  # we raise our own, clearer error
    try:
        mol = Chem.MolFromSmiles(smiles.strip())
    finally:
        RDLogger.EnableLog("rdApp.*")
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")
    if len(Chem.GetMolFrags(mol)) > 1:
        raise ValueError("Please give a single molecule (no '.'-separated fragments)")
    return Chem.AddHs(mol)


def mol_from_xyz(xyz: str, charge: int = 0) -> Chem.Mol:
    """Build an RDKit molecule (with bonds and bond orders) from an XYZ block.

    Atom order is kept exactly as in the file, so labels match your
    ORCA / Gaussian / xtb numbering.
    """
    lines = xyz.strip().splitlines()
    # Accept bare coordinate lists without the two header lines.
    if len(lines[0].split()) != 1:
        lines = [str(len(lines)), ""] + lines
    mol = Chem.MolFromXYZBlock("\n".join(lines) + "\n")
    if mol is None:
        raise ValueError("Could not read XYZ block")
    try:
        rdDetermineBonds.DetermineBonds(mol, charge=charge)
    except Exception:  # bond orders can fail for unusual species; connectivity is enough
        mol = Chem.MolFromXYZBlock("\n".join(lines) + "\n")
        rdDetermineBonds.DetermineConnectivity(mol)
    return mol


def embed_lowest_conformer(mol: Chem.Mol, n_confs: int = 10, seed: int = 42) -> Chem.Mol:
    """Embed ``n_confs`` ETKDG conformers, MMFF-optimise, keep the lowest one."""
    mol = Chem.Mol(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_confs, params=params))
    if not conf_ids:
        params.useRandomCoords = True
        conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_confs, params=params))
    if not conf_ids:
        raise ValueError("RDKit could not generate 3D coordinates for this molecule")

    if AllChem.MMFFHasAllMoleculeParams(mol):
        results = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=2000)
    else:
        results = AllChem.UFFOptimizeMoleculeConfs(mol, maxIters=2000)
    energies = [e for (_, e) in results]
    best = conf_ids[min(range(len(energies)), key=energies.__getitem__)]

    out = Chem.Mol(mol)
    out.RemoveAllConformers()
    out.AddConformer(Chem.Conformer(mol.GetConformer(best)), assignId=True)
    return out


def embed_conformers(mol: Chem.Mol, n_confs: int = 10, seed: int = 42,
                     prune_rms: float = 0.5) -> list[Chem.Mol]:
    """Distinct ETKDG conformers (RMS-pruned), force-field optimised, lowest first."""
    mol = Chem.Mol(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.pruneRmsThresh = prune_rms
    conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_confs, params=params))
    if not conf_ids:
        return [embed_lowest_conformer(mol, n_confs=n_confs, seed=seed)]
    if AllChem.MMFFHasAllMoleculeParams(mol):
        results = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=2000)
    else:
        results = AllChem.UFFOptimizeMoleculeConfs(mol, maxIters=2000)
    order = sorted(range(len(conf_ids)), key=lambda i: results[i][1])
    out = []
    for i in order:
        m = Chem.Mol(mol)
        m.RemoveAllConformers()
        m.AddConformer(Chem.Conformer(mol.GetConformer(conf_ids[i])), assignId=True)
        out.append(m)
    return out


def mol_to_xyz(mol: Chem.Mol, title: str = "fukuimap") -> str:
    block = Chem.MolToXYZBlock(mol)
    lines = block.splitlines()
    lines[1] = title
    return "\n".join(lines) + "\n"


def set_coordinates_from_xyz(mol: Chem.Mol, xyz: str) -> Chem.Mol:
    """Copy coordinates from an XYZ block (same atom order) into ``mol``."""
    from rdkit.Geometry import Point3D

    lines = xyz.strip().splitlines()
    n = int(lines[0].split()[0])
    if n != mol.GetNumAtoms():
        raise ValueError("Atom count mismatch between molecule and XYZ")
    mol = Chem.Mol(mol)
    conf = mol.GetConformer()
    for i, line in enumerate(lines[2 : 2 + n]):
        sym, x, y, z = line.split()[:4]
        if sym.capitalize() != mol.GetAtomWithIdx(i).GetSymbol():
            raise ValueError(f"Atom {i} element mismatch ({sym} vs {mol.GetAtomWithIdx(i).GetSymbol()})")
        conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
    return mol


def hydrogen_parents(mol: Chem.Mol) -> list[int]:
    """Index of the heavy atom each atom is condensed onto (itself if heavy)."""
    parents = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            heavy = [n.GetIdx() for n in atom.GetNeighbors() if n.GetAtomicNum() > 1]
            parents.append(heavy[0] if heavy else atom.GetIdx())
        else:
            parents.append(atom.GetIdx())
    return parents


def atom_labels(mol: Chem.Mol) -> list[str]:
    """Labels like ``C1``, ``O4`` using 1-based file order (same as ORCA/xtb)."""
    return [f"{a.GetSymbol()}{a.GetIdx() + 1}" for a in mol.GetAtoms()]


def unpaired_electrons(mol: Chem.Mol) -> int:
    return sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
