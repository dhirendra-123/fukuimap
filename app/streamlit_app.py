"""FukuiMap web app.  Run with:  streamlit run app/streamlit_app.py"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import streamlit as st

import fukuimap as fm
from fukuimap.report import render_report
from fukuimap.results import KIND_INFO
from fukuimap.xtb import ALPB_SOLVENTS

MAX_ATOMS_WEB = 120
MAX_ATOMS_DFT = 30

EXAMPLES = {
    "Indole (EAS → C3)": "c1ccc2[nH]ccc2c1",
    "Anisole (EAS → o/p)": "COc1ccccc1",
    "Nitrobenzene (EAS → meta)": "O=[N+]([O-])c1ccccc1",
    "Cyclohexenone (Michael acceptor)": "O=C1CCCC=C1",
    "Acrolein": "C=CC=O",
    "Pyridine": "c1ccncc1",
    "Lignin G-unit model (creosol)": "COc1cc(C)ccc1O",
    "Lignin G-unit phenolate (alkaline)": "COc1cc(C)ccc1[O-]",
    "Furfural": "O=Cc1ccco1",
}

st.set_page_config(page_title="FukuiMap · reactivity site maps", page_icon="⚗️", layout="wide")


def embed_html(html: str, height: int) -> None:
    """Embed app-generated HTML. Inputs are numbers and RDKit-written XYZ, never raw user HTML."""
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:  # Streamlit < 1.50
        import streamlit.components.v1 as components
        components.html(html, height=height, scrolling=True)


@st.cache_data(show_spinner=False, max_entries=256)
def run_xtb(smiles, xyz, charge, solvent, ensemble, condense_h):
    return fm.analyze(smiles, xyz=xyz, charge=charge, solvent=solvent, ensemble=ensemble,
                      condense_h=condense_h, max_atoms=MAX_ATOMS_WEB)


@st.cache_data(show_spinner=False, max_entries=64)
def run_dft(smiles, xyz, charge, basis, solvent, condense_h):
    from fukuimap.dft_pyscf import analyze_dft
    return analyze_dft(smiles, xyz=xyz, charge=charge, basis=basis, solvent=solvent,
                       condense_h=condense_h, max_atoms=MAX_ATOMS_DFT)


def run_outputs(files, scheme, condense_h):
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for f in files:
            p = Path(tmp) / Path(f.name).name
            p.write_bytes(f.getvalue())
            paths.append(p)
        return fm.from_outputs(*paths, scheme=scheme, condense_h=condense_h)  # ORCA, Gaussian or Q-Chem


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("FukuiMap")
    engine = st.radio("Engine", ["Fast (GFN-xTB)", "DFT (PySCF)", "My DFT outputs"],
                      help="xTB: seconds, benchmarked. DFT: B3LYP + Hirshfeld, gives isosurfaces "
                           "(small molecules). Your outputs: upload N, N+1, N−1 single points from ORCA, "
                           "Gaussian or Q-Chem.")
    smiles = xyz = None
    charge = None
    orca_files = []
    if engine != "My DFT outputs":
        mode = st.radio("Input", ["SMILES", "XYZ geometry"], horizontal=True)
        if mode == "SMILES":
            example = st.selectbox("Examples", ["—"] + list(EXAMPLES))
            smiles = st.text_input("SMILES", value=EXAMPLES.get(example, "c1ccc2[nH]ccc2c1"))
        else:
            up = st.file_uploader("Upload .xyz (e.g. your optimised geometry)", type=["xyz"])
            pasted = st.text_area("…or paste XYZ", height=120)
            xyz = up.read().decode() if up else (pasted.strip() or None)
            charge = int(st.number_input("Total charge", value=0, step=1))
    else:
        orca_files = st.file_uploader("ORCA, Gaussian or Q-Chem outputs (parent + one or two ions)",
                                      type=["out", "log", "gz"], accept_multiple_files=True)
        scheme = st.selectbox("Charge scheme", ["hirshfeld", "cm5", "mulliken", "loewdin", "chelpg", "mk"],
                              help="CM5 and MK need Gaussian or Q-Chem; Löwdin needs ORCA.")
        st.caption("No outputs yet? Run `fukuimap orca-inputs` (or gaussian-inputs, qchem-inputs) "
                   "`\"SMILES\" -o job/` and submit job/ to your cluster.")

    if engine == "Fast (GFN-xTB)":
        solvent = st.selectbox("Implicit solvent (ALPB)", ["gas phase"] + list(ALPB_SOLVENTS))
        ensemble = st.slider("Conformers to Boltzmann-average", 1, 20, 1,
                             help="1 = lowest conformer only. Use more for flexible molecules.")
    elif engine == "DFT (PySCF)":
        from fukuimap.dft_pyscf import DIELECTRIC
        solvent = st.selectbox("Implicit solvent (C-PCM)", ["gas phase"] + sorted(DIELECTRIC))
        basis = st.selectbox("Basis set", ["def2-svp", "6-31g*", "def2-tzvp"],
                             help="B3LYP (ORCA's VWN5 definition). def2-TZVP is slow in a browser session.")
        st.caption(f"Up to {MAX_ATOMS_DFT} atoms; expect 15 s – 3 min.")
    condense_h = st.checkbox("Fold H onto parent atom", value=True, help="Recommended: the C–H unit reacts.")
    go = st.button("Compute reactivity map", type="primary", width="stretch")

# ---------------------------------------------------------------- run
if go:
    try:
        with st.spinner("Computing N, N+1 and N−1 electron systems…"):
            if engine == "Fast (GFN-xTB)":
                if not (smiles or xyz):
                    raise ValueError("Please provide a SMILES string or an XYZ geometry.")
                res = run_xtb(smiles, xyz, charge, None if solvent == "gas phase" else solvent, ensemble, condense_h)
            elif engine == "DFT (PySCF)":
                if not (smiles or xyz):
                    raise ValueError("Please provide a SMILES string or an XYZ geometry.")
                res = run_dft(smiles, xyz, charge, basis, None if solvent == "gas phase" else solvent, condense_h)
            else:
                if len(orca_files) < 2:
                    raise ValueError("Upload the parent output and at least one ion output.")
                res = run_outputs(orca_files, scheme, condense_h)
        st.session_state.result = res
    except fm.XTBNotFoundError as exc:
        st.error(str(exc))
    except Exception as exc:  # show the message, not a traceback
        st.error(f"Calculation failed: {exc}")

if "result" not in st.session_state:
    st.title("FukuiMap")
    st.markdown(
        "**Where will your molecule react?** Condensed Fukui functions, the dual descriptor and Parr "
        "functions from GFN-xTB (seconds), DFT with Hirshfeld charges, or your own ORCA, Gaussian or "
        "Q-Chem outputs, "
        "explored in an interactive 3D/2D report.\n\n"
        "Pick an engine and a molecule in the sidebar, then press **Compute reactivity map**.")
    st.stop()

res: fm.FukuiResult = st.session_state.result
if res.charge < 0 and not res.settings.get("solvent"):
    st.warning("Anion in the gas phase: the N+1 species is often unbound, so EA and ω are unreliable. "
               "Use an implicit solvent for anions.")
for w in res.warnings:
    st.warning(w)

html = render_report(res)
embed_html(html, height=1560)

st.subheader("Downloads")
c = st.columns(5)
c[0].download_button("Interactive report (.html)", html, "fukuimap_report.html", "text/html")
c[1].download_button("Per-site table (.csv)", res.sites.to_csv(index=False), "fukuimap_sites.csv", "text/csv")
c[2].download_button("All results (.json)", json.dumps(res.to_dict(), indent=2, default=float),
                     "fukuimap.json", "application/json")
c[3].download_button("Geometry (.xyz)", res.xyz, "fukuimap_geometry.xyz", "chemical/x-xyz")
if res.cubes:
    import io
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for k, text in res.cubes.items():
            z.writestr(f"{k}.cube", text)
    c[4].download_button("Fukui cube files (.zip)", buf.getvalue(), "fukuimap_cubes.zip", "application/zip")

with st.expander("Method, equations and limits"):
    st.markdown(r"""
Three vertical calculations at one geometry give atomic charges $q_k$ for the **N**, **N+1** and **N−1**
electron systems:
$f_k^+ = q_k(N) - q_k(N+1)$ (nucleophile attacks), $f_k^- = q_k(N-1) - q_k(N)$ (electrophile attacks),
$f_k^0 = \tfrac12(f_k^+ + f_k^-)$ (radical), $\Delta f_k = f_k^+ - f_k^-$ (dual descriptor).
Parr functions $P^\pm_k$ are the atomic spin populations of the radical anion/cation.
Global indices: $\mu = -(IP+EA)/2$, $\eta = IP-EA$, $\omega = \mu^2/2\eta$.

**Engines.** xTB: GFN1 charges (CM5) on a GFN2 geometry, global indices from GFN2 energies.
DFT: B3LYP/def2-SVP with Hirshfeld charges (PySCF), plus real-space $f^\pm(\mathbf r)$ isosurfaces.
Your outputs: ORCA (Hirshfeld/Mulliken/Löwdin/CHELPG), Gaussian or Q-Chem (Hirshfeld/CM5/Mulliken/
CHELPG/MK). Same atoms in the same order, same geometry (checked after superposition).

**Validation** (see the repository's `benchmark/` and `docs/TESTING.md`): 29/31 textbook cases;
78.7% top-1 on RegioSQM20's 525-compound EAS set (RegioSQM20 itself: 85.5%);
ORCA vs PySCF Hirshfeld Fukui agree to 0.004 e per atom.

Fukui indices are an electronic, frontier-orbital guide: they ignore sterics and kinetics beyond the
frontier picture. Confirm key conclusions with transition-state calculations.
""")
st.caption(" · ".join(f"{v['symbol']} {v['short']}" for v in KIND_INFO.values()))
