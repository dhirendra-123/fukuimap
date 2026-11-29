"""2D (RDKit SVG) and 3D (py3Dmol) reactivity maps."""

from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from .results import FukuiResult

__all__ = ["color_for", "draw_2d", "view_3d_html"]

# Sequential: white -> amber -> deep red.  Diverging: blue -> white -> red.
_SEQ = [(1.00, 1.00, 1.00), (1.00, 0.80, 0.40), (0.90, 0.35, 0.15), (0.60, 0.05, 0.10)]
_DIV_NEG = [(1.00, 1.00, 1.00), (0.55, 0.75, 0.95), (0.15, 0.35, 0.80)]
_DIV_POS = [(1.00, 1.00, 1.00), (0.98, 0.65, 0.55), (0.80, 0.10, 0.15)]


def _interp(stops, t: float) -> tuple[float, float, float]:
    t = float(np.clip(t, 0.0, 1.0)) * (len(stops) - 1)
    i = min(int(t), len(stops) - 2)
    frac = t - i
    a, b = np.array(stops[i]), np.array(stops[i + 1])
    return tuple(float(x) for x in a + (b - a) * frac)


GAMMA = 1.6  # >1 makes the leading sites stand out from the pack


def color_for(value: float, vmax: float, diverging: bool = False, vmin: float = 0.0
              ) -> tuple[float, float, float]:
    """RGB colour (0–1 floats) for a descriptor value.

    Sequential maps are scaled from ``vmin`` (white) to ``vmax`` (darkest);
    diverging maps from -vmax (blue) through 0 (white) to +vmax (red).
    """
    if vmax <= 0 or vmax <= vmin:
        return (1.0, 1.0, 1.0)
    if diverging:
        return _interp(_DIV_POS if value >= 0 else _DIV_NEG, (abs(value) / vmax) ** (1 / GAMMA))
    t = (max(value, vmin) - vmin) / (vmax - vmin)
    return _interp(_SEQ, t ** GAMMA)


def _scale(values: dict[int, float], diverging: bool) -> tuple[float, float]:
    vals = list(values.values()) or [0.0]
    if diverging:
        return 0.0, max(abs(v) for v in vals)
    return max(min(vals), 0.0), max(vals)


def _hex(rgb) -> str:
    return "#{:02x}{:02x}{:02x}".format(*(int(round(255 * c)) for c in rgb))


def _values_by_index(result: FukuiResult, kind: str) -> dict[int, float]:
    return dict(zip(result.sites["index"].astype(int), result.sites[kind].astype(float)))


def draw_2d(result: FukuiResult, kind: str = "f_minus", size: tuple[int, int] = (520, 420),
            show_values: bool = True, legend: bool = True) -> str:
    """SVG of the heavy-atom skeleton, atoms shaded by the chosen descriptor."""
    values = _values_by_index(result, kind)
    diverging = kind == "dual"
    vmin, vmax = _scale(values, diverging)

    mol = Chem.Mol(result.mol)
    for atom in mol.GetAtoms():
        atom.SetIntProp("fm_idx", atom.GetIdx())
    try:
        mol2d = Chem.RemoveHs(mol)
    except Exception:
        mol2d = Chem.RemoveHs(mol, sanitize=False)
    mol2d.RemoveAllConformers()
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(mol2d)

    hl_atoms, hl_colors, hl_radii = [], {}, {}
    for atom in mol2d.GetAtoms():
        orig = atom.GetIntProp("fm_idx")
        v = values.get(orig)
        if v is None:
            continue
        hl_atoms.append(atom.GetIdx())
        hl_colors[atom.GetIdx()] = color_for(v, vmax, diverging, vmin)
        rel = abs(v) / vmax if diverging else (v - vmin) / (vmax - vmin) if vmax > vmin else 0.0
        hl_radii[atom.GetIdx()] = 0.25 + 0.30 * max(rel, 0.0)
        note = f"{atom.GetSymbol()}{orig + 1}"
        if show_values:
            note += f" {v:+.2f}" if diverging else f" {v:.2f}"
        atom.SetProp("atomNote", note)

    drawer = rdMolDraw2D.MolDraw2DSVG(*size)
    opts = drawer.drawOptions()
    opts.annotationFontScale = 0.55
    opts.fillHighlights = True
    opts.clearBackground = True
    opts.padding = 0.12
    opts.legendFontSize = 15
    text = ""
    if legend:
        from .results import KIND_INFO
        info = KIND_INFO[kind]
        text = (f"{info['ascii']}: red = electrophilic site, blue = nucleophilic site" if diverging
                else f"{info['ascii']} ({info['short']}): darker = more reactive")
    drawer.DrawMolecule(mol2d, highlightAtoms=hl_atoms, highlightAtomColors=hl_colors,
                        highlightAtomRadii=hl_radii, highlightBonds=[], legend=text)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def view_3d_html(result: FukuiResult, kind: str = "f_minus", width: int = 520, height: int = 400,
                 n_labels: int = 3) -> str:
    """Self-contained HTML (py3Dmol) of the 3D geometry with descriptor spheres."""
    import py3Dmol

    values = _values_by_index(result, kind)
    diverging = kind == "dual"
    vmin, vmax = _scale(values, diverging)
    vmax = vmax or 1.0

    view = py3Dmol.view(width=width, height=height)
    view.addModel(result.xyz, "xyz")
    view.setStyle({}, {"stick": {"radius": 0.13}, "sphere": {"scale": 0.18}})
    conf = result.mol.GetConformer()
    for idx, v in values.items():
        p = conf.GetAtomPosition(idx)
        frac = abs(v) / vmax if diverging else (v - vmin) / (vmax - vmin) if vmax > vmin else 0.0
        if frac < 0.15:
            continue
        view.addSphere({
            "center": {"x": p.x, "y": p.y, "z": p.z},
            "radius": 0.30 + 0.70 * frac,
            "color": _hex(color_for(v, vmax, diverging, vmin)),
            "opacity": 0.72,
        })
    ranked = sorted(values.items(), key=lambda kv: kv[1], reverse=True)
    if diverging:  # label the strongest sites of both signs
        ranked = sorted(values.items(), key=lambda kv: abs(kv[1]), reverse=True)
    for idx, v in ranked[:n_labels]:
        p = conf.GetAtomPosition(idx)
        sym = result.mol.GetAtomWithIdx(idx).GetSymbol()
        view.addLabel(f"{sym}{idx + 1}  {v:+.2f}" if diverging else f"{sym}{idx + 1}  {v:.2f}", {
            "position": {"x": p.x, "y": p.y, "z": p.z},
            "fontSize": 12, "fontColor": "black", "backgroundColor": "white",
            "backgroundOpacity": 0.8, "borderThickness": 0,
        })
    view.zoomTo()
    view.zoom(1.25)
    view.setBackgroundColor("white")
    return view._make_html()
