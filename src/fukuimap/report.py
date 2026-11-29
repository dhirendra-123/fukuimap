"""Interactive, self-contained HTML reactivity report.

One file, no internet needed (3Dmol.js is inlined): a 3D viewer with
Fukui-coloured molecular surfaces, condensed-index spheres or real-space DFT
isosurfaces; a ranked bar chart, a 2D structure overlay and a sortable table
that all highlight together; palettes, colour bar and PNG/SVG/CSV export.
Used by the web app (embedded) and by ``fukuimap ... --html report.html``.
"""

from __future__ import annotations

import json
import math
from importlib import resources
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from . import geometry as G
from .results import KIND_INFO, FukuiResult

__all__ = ["render_report", "report_data", "save_report"]


def _clean(v):
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        return None if math.isnan(v) else round(float(v), 5)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def _structure_2d(result: FukuiResult, size=(560, 420)) -> tuple[str, dict[int, list[float]]]:
    """Clean RDKit depiction plus canvas coordinates of every heavy atom."""
    mol = Chem.Mol(result.mol)
    for a in mol.GetAtoms():
        a.SetIntProp("fm_idx", a.GetIdx())
    try:
        m2 = Chem.RemoveHs(mol)
    except Exception:
        m2 = Chem.RemoveHs(mol, sanitize=False)
    m2.RemoveAllConformers()
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(m2)
    d = rdMolDraw2D.MolDraw2DSVG(*size)
    o = d.drawOptions()
    o.clearBackground = False
    o.padding = 0.14
    o.bondLineWidth = 2
    o.minFontSize = 14
    o.additionalAtomLabelPadding = 0.12
    d.DrawMolecule(m2)
    d.FinishDrawing()
    coords = {}
    for a in m2.GetAtoms():
        p = d.GetDrawCoords(a.GetIdx())
        coords[a.GetIntProp("fm_idx")] = [round(p.x, 2), round(p.y, 2)]
    svg = d.GetDrawingText()
    svg = svg[svg.index("<svg"):]  # drop XML prolog for inline use
    return svg, coords


def report_data(result: FukuiResult) -> dict:
    mol = result.mol
    conf = mol.GetConformer()
    parents = G.hydrogen_parents(mol)
    kinds = [k for k in KIND_INFO if k in result.available_kinds]
    folded = result.settings.get("condense_h", True)
    site_by_idx = result.sites.set_index("index")

    atoms = []
    for a in mol.GetAtoms():
        i = a.GetIdx()
        p = conf.GetAtomPosition(i)
        raw = {k: _clean(result.atoms.loc[i, k]) for k in kinds + ["q_N"]}
        host = i if a.GetAtomicNum() > 1 else parents[i]
        site = {k: _clean(site_by_idx.loc[host, k]) if host in site_by_idx.index else None
                for k in kinds + ["q_N"]}
        atoms.append({
            "i": i, "el": a.GetSymbol(), "label": f"{a.GetSymbol()}{i + 1}", "heavy": a.GetAtomicNum() > 1,
            "parent": host, "nH": a.GetTotalNumHs(includeNeighbors=True), "xyz": [p.x, p.y, p.z],
            "raw": raw, "site": site,
        })
    svg, coords2d = _structure_2d(result)
    return {
        "smiles": result.smiles, "method": result.method, "charge": result.charge,
        "multiplicity": result.multiplicity, "folded": folded,
        "global": {k: _clean(v) for k, v in result.global_descriptors.items()},
        "gap": _clean(result.homo_lumo_gap_eV), "warnings": result.warnings,
        "kinds": kinds, "kindInfo": {k: KIND_INFO[k] for k in kinds},
        "atoms": atoms, "xyz": result.xyz, "svg2d": svg, "coords2d": coords2d,
        "cubes": result.cubes,
    }


def _three_dmol_js() -> str:
    return (resources.files("fukuimap") / "_static" / "3Dmol-min.js").read_text(encoding="utf-8")


def render_report(result: FukuiResult, title: str | None = None, inline_js: bool = True,
                  exports: bool = True) -> str:
    """Return the complete HTML document.

    ``exports=False`` hides the download buttons (for hosts that block downloads).
    """
    data = json.dumps(report_data(result), separators=(",", ":")).replace("</", "<\\/")
    lib = (f"<script>{_three_dmol_js()}</script>" if inline_js else
           '<script src="https://cdn.jsdelivr.net/npm/3dmol@2.5.5/build/3Dmol-min.js"></script>')
    title = title or f"FukuiMap · {result.smiles}"
    return (_TEMPLATE.replace("__TITLE__", _esc(title)).replace("__LIB__", lib)
            .replace("__BODYCLASS__", "" if exports else "noexport").replace("__DATA__", data))


def save_report(result: FukuiResult, path: str | Path, **kw) -> Path:
    path = Path(path)
    path.write_text(render_report(result, **kw), encoding="utf-8")
    return path


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
__LIB__
<style>
:root{--bg:#f6f5f2;--card:#fff;--ink:#1d1d1f;--mute:#6b6b70;--line:#e4e2dc;--acc:#b4232a;--acc2:#1f4e9c;
--r:14px;--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
*{box-sizing:border-box}html,body{margin:0;background:var(--bg);color:var(--ink);
font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,Helvetica,Arial,sans-serif}
header{padding:18px 22px 6px}h1{font-size:20px;margin:0;letter-spacing:-.01em}
h1 .brand{color:var(--acc)}.smiles{font-family:var(--mono);font-size:13px;color:var(--mute);word-break:break-all}
.method{font-size:12.5px;color:var(--mute);margin-top:2px}
.chips{display:flex;flex-wrap:wrap;gap:8px;padding:8px 22px 4px}
.chip{background:var(--card);border:1px solid var(--line);border-radius:999px;padding:5px 12px;font-size:12.5px}
.chip b{font-weight:650}
.warn{margin:6px 22px;padding:8px 12px;border-radius:10px;background:#fff4e5;border:1px solid #f3c98b;font-size:12.5px}
.grid{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(0,1fr);gap:14px;padding:12px 22px 22px}
@media (max-width:900px){.grid{grid-template-columns:1fr;padding:10px}.chips,header{padding-left:12px;padding-right:12px}}
.card{background:var(--card);border:1px solid var(--line);border-radius:var(--r);overflow:hidden;position:relative}
.card h2{font-size:13px;font-weight:650;margin:0;padding:11px 14px 0;color:var(--mute);text-transform:uppercase;letter-spacing:.05em}
.toolbar{display:flex;flex-wrap:wrap;gap:6px;padding:10px 12px;border-bottom:1px solid var(--line);align-items:center}
.seg{display:inline-flex;background:#efede8;border-radius:10px;padding:2px}
.seg button{border:0;background:transparent;padding:6px 10px;border-radius:8px;font:inherit;font-size:13px;cursor:pointer;color:var(--ink)}
.seg button.on{background:#fff;box-shadow:0 1px 2px rgba(0,0,0,.12);font-weight:650}
.seg button:disabled{opacity:.35;cursor:not-allowed}
select,.btn{font:inherit;font-size:13px;border:1px solid var(--line);background:#fff;border-radius:9px;padding:5px 9px;cursor:pointer}
.btn:hover{border-color:#bbb}label.tg{font-size:12.5px;color:var(--mute);display:inline-flex;gap:5px;align-items:center;cursor:pointer}
#viewer{width:100%;height:520px;position:relative}
@media (max-width:900px){#viewer{height:380px}}
.legend{display:flex;align-items:center;gap:10px;padding:10px 14px;border-top:1px solid var(--line);font-size:12.5px;color:var(--mute)}
.bar{flex:1;height:12px;border-radius:6px;border:1px solid var(--line)}
.legend .t{font-family:var(--mono);color:var(--ink)}
.slider{display:none;align-items:center;gap:6px;font-size:12.5px;color:var(--mute)}
.slider input{width:120px}
#tip{position:fixed;pointer-events:none;background:rgba(20,20,22,.94);color:#fff;border-radius:10px;padding:9px 11px;
font-size:12.5px;line-height:1.5;z-index:50;display:none;min-width:150px;box-shadow:0 6px 24px rgba(0,0,0,.25)}
#tip .h{font-weight:700;font-size:13.5px;margin-bottom:3px}#tip td{padding:0 6px 0 0}#tip td.v{font-family:var(--mono);text-align:right}
#tip tr.cur td{color:#ffd27a}
.side{display:flex;flex-direction:column;gap:14px}
#bars svg{display:block;width:100%}
#s2d{padding:4px 8px 8px}#s2d svg{width:100%;height:auto;display:block}
.tablewrap{max-height:340px;overflow:auto}
table.dt{border-collapse:collapse;width:100%;font-size:12.5px}
table.dt th{position:sticky;top:0;background:#faf9f6;text-align:right;padding:7px 9px;border-bottom:1px solid var(--line);cursor:pointer;white-space:nowrap;user-select:none}
table.dt th:first-child,table.dt td:first-child{text-align:left}
table.dt td{padding:5px 9px;border-bottom:1px solid #f0eee9;text-align:right;font-family:var(--mono)}
table.dt tr.hl td{background:#fff1d6}table.dt tr:hover td{background:#f7f5ef}
.foot{padding:0 22px 26px;color:var(--mute);font-size:12px}
.foot a{color:var(--acc2)}
.top3{padding:6px 14px 12px;font-size:13px}.top3 .pill{display:inline-block;border-radius:8px;padding:2px 8px;margin:2px 4px 2px 0;font-weight:650;color:#fff}
.noexport .dl{display:none}.exnote{display:none}.noexport .exnote{display:inline}
</style></head><body class="__BODYCLASS__">
<header><h1><span class="brand">FukuiMap</span> · reactivity map</h1>
<div class="smiles" id="smiles"></div><div class="method" id="method"></div></header>
<div class="chips" id="chips"></div><div id="warns"></div>
<div class="grid">
 <div class="card">
  <div class="toolbar">
   <div class="seg" id="kindSeg"></div>
  </div>
  <div class="toolbar">
   <div class="seg" id="modeSeg">
    <button data-m="surface">Surface</button><button data-m="spheres">Spheres</button><button data-m="iso">Isosurface</button>
   </div>
   <select id="palette" title="Colour palette">
    <option value="ember">Ember</option><option value="viridis">Viridis (CB-safe)</option><option value="mono">Mono red</option>
   </select>
   <label class="tg"><input type="checkbox" id="showH" checked>H</label>
   <label class="tg"><input type="checkbox" id="labels" checked>Labels</label>
   <label class="tg"><input type="checkbox" id="spin">Spin</label>
   <span class="slider" id="opSl">opacity <input type="range" id="opacity" min="0.3" max="1" step="0.05" value="0.88"></span>
   <span class="slider" id="isoSl">isovalue <input type="range" id="iso" min="-3.3" max="-1.3" step="0.05" value="-2.4"><span class="t" id="isoV"></span></span>
   <button class="btn dl" id="png3d" title="High-resolution PNG of the 3D view">PNG ⤓</button>
   <button class="btn" id="reset">Reset</button>
  </div>
  <div id="viewer"></div>
  <div class="legend"><span id="lgName"></span><span class="t" id="lgMin"></span><div class="bar" id="lgBar"></div><span class="t" id="lgMax"></span></div>
  <div class="top3" id="top3"></div>
 </div>
 <div class="side">
  <div class="card"><h2>Ranking</h2><div id="bars"></div></div>
  <div class="card"><h2 style="display:flex;justify-content:space-between;align-items:center">2D map
    <span><button class="btn dl" id="svg2d">SVG ⤓</button> <button class="btn dl" id="png2d">PNG 600 dpi ⤓</button></span></h2>
   <div id="s2d"></div></div>
 </div>
 <div class="card" style="grid-column:1/-1"><h2 style="display:flex;justify-content:space-between;align-items:center">All sites
   <button class="btn dl" id="csv">CSV ⤓</button></h2><div class="tablewrap"><table class="dt" id="tbl"></table></div></div>
</div>
<div class="foot">Hover or tap an atom, bar, circle or row to link all views. Condensed values
<span id="foldNote"></span>. Generated by FukuiMap (open source). Fukui indices are an electronic,
frontier-orbital guide; confirm key conclusions with transition-state calculations.
<span class="exnote">PNG/SVG/CSV export works in the downloaded HTML file (<code>fukuimap ... --html report.html</code>).</span></div>
<div id="tip"></div>
<script>
const D=__DATA__;
const $=s=>document.querySelector(s);
const SEQ={ember:["#fff7ec","#fdd49e","#fc8d59","#d7301f","#7f0000"],
 viridis:["#fde725","#5ec962","#21918c","#3b528b","#440154"],mono:["#ffffff","#f4b6b6","#e05a5a","#a50f15","#5c0008"]};
const DIV={ember:["#2166ac","#92c5de","#f7f7f7","#f4a582","#b2182b"],viridis:["#3b4cc0","#9abbff","#f2f2f2","#f6a385","#b40426"],
 mono:["#1f4e9c","#a9c4ea","#ffffff","#f4b6b6","#a50f15"]};
const st={kind:D.kinds[0],mode:"surface",palette:"ember",showH:true,labels:true,sel:null,hover:null,opacity:.88,iso:-2.4};
const isDiv=k=>k==="dual";
function hex2rgb(h){return [1,3,5].map(i=>parseInt(h.slice(i,i+2),16))}
function lerp(cs,t){t=Math.max(0,Math.min(1,t));const x=t*(cs.length-1),i=Math.min(Math.floor(x),cs.length-2),f=x-i;
 const a=hex2rgb(cs[i]),b=hex2rgb(cs[i+1]);return "#"+a.map((v,j)=>Math.round(v+(b[j]-v)*f).toString(16).padStart(2,"0")).join("")}
function siteVals(k){return D.atoms.filter(a=>a.heavy&&a.site[k]!=null).map(a=>({a,v:a.site[k]}))}
function range(k){const v=siteVals(k).map(o=>o.v);if(!v.length)return[0,1];
 if(isDiv(k)){const m=Math.max(...v.map(Math.abs))||1;return[-m,m]}return[Math.max(0,Math.min(...v)),Math.max(...v)||1]}
function col(v,k){if(v==null)return"#cccccc";const[lo,hi]=range(k);
 if(isDiv(k))return lerp(DIV[st.palette],(v-lo)/(hi-lo));return lerp(SEQ[st.palette],Math.pow((v-lo)/((hi-lo)||1),1.15))}
function rel(v,k){const[lo,hi]=range(k);return isDiv(k)?Math.abs(v)/hi:(v-lo)/((hi-lo)||1)}
function val3d(a,k){return D.folded?a.site[k]:a.raw[k]}
function fmt(v){return v==null?"–":(Math.abs(v)<10?v.toFixed(3):v.toFixed(2))}
const info=k=>D.kindInfo[k];
// ---------- header
$("#smiles").textContent=D.smiles;$("#method").textContent=D.method;
const G=D.global,chips=[];
[["IP_eV","IP"],["EA_eV","EA"],["hardness_eV","η"],["electrophilicity_eV","ω"]].forEach(([k,l])=>{if(G[k]!=null)chips.push(`<span class="chip">${l} <b>${G[k].toFixed(2)}</b> eV</span>`)});
if(D.gap!=null)chips.push(`<span class="chip">HOMO–LUMO <b>${D.gap.toFixed(2)}</b> eV</span>`);
chips.push(`<span class="chip">charge <b>${D.charge}</b> · mult <b>${D.multiplicity}</b></span>`);
$("#chips").innerHTML=chips.join("");
$("#warns").innerHTML=D.warnings.map(w=>`<div class="warn">⚠ ${w}</div>`).join("");
$("#foldNote").textContent=D.folded?"include the hydrogens bonded to each atom (C–H units)":"are per atom (hydrogens not folded)";
// ---------- descriptor + mode controls
$("#kindSeg").innerHTML=D.kinds.map(k=>`<button data-k="${k}" title="${info(k).title}">${info(k).symbol} <span style="font-weight:400;color:#777">${info(k).short}</span></button>`).join("");
document.querySelectorAll("#kindSeg button").forEach(b=>b.onclick=()=>{st.kind=b.dataset.k;
 if(st.mode==="iso"&&!D.cubes[st.kind])st.mode="surface";refresh()});
document.querySelectorAll("#modeSeg button").forEach(b=>b.onclick=()=>{st.mode=b.dataset.m;refresh()});
$("#palette").onchange=e=>{st.palette=e.target.value;refresh()};
$("#showH").onchange=e=>{st.showH=e.target.checked;draw3d()};
$("#labels").onchange=e=>{st.labels=e.target.checked;drawOverlay();draw2d()};
$("#spin").onchange=e=>viewer.spin(e.target.checked?"y":false);
$("#opacity").oninput=e=>{st.opacity=+e.target.value;draw3d()};
$("#iso").oninput=e=>{st.iso=+e.target.value;$("#isoV").textContent=Math.pow(10,st.iso).toFixed(4);draw3d()};
const Z=innerWidth<700?0.92:1.15;
$("#reset").onclick=()=>{viewer.zoomTo();viewer.zoom(Z);viewer.render()};
// ---------- 3D
const viewer=$3Dmol.createViewer($("#viewer"),{backgroundColor:"white",antialias:true});
const model=viewer.addModel(D.xyz,"xyz");
const tip=$("#tip");
function tipHtml(a){const h=D.atoms[a.parent];let rows=D.kinds.map(k=>`<tr class="${k===st.kind?"cur":""}"><td>${info(k).symbol}</td><td class="v">${fmt(h.site[k])}</td></tr>`).join("");
 rows+=`<tr><td>q(N)</td><td class="v">${fmt(h.site.q_N)}</td></tr>`;
 const sub=a.heavy?(h.nH?` (with ${h.nH} H)`:""):` → folded onto ${h.label}`;
 return `<div class="h">${a.label}${sub}</div><table>${rows}</table>`}
function showTip(a,x,y){tip.innerHTML=tipHtml(a);tip.style.display="block";
 const w=tip.offsetWidth,hh=tip.offsetHeight;tip.style.left=Math.min(x+14,innerWidth-w-8)+"px";tip.style.top=Math.min(y+14,innerHeight-hh-8)+"px"}
function hideTip(){tip.style.display="none"}
let lastMouse=[0,0];document.addEventListener("mousemove",e=>{lastMouse=[e.clientX,e.clientY]});
model.setHoverable({},true,(atom)=>{const a=D.atoms[atom.index];setHover(a.parent);showTip(a,...lastMouse)},()=>{setHover(null);hideTip()});
model.setClickable({},true,(atom)=>{const a=D.atoms[atom.index];st.sel=st.sel===a.parent?null:a.parent;showTip(a,...lastMouse);linked()});
function draw3d(){
 viewer.removeAllSurfaces();
 const k=st.kind;
 viewer.setStyle({},{stick:{radius:.14,colorscheme:"grayCarbon"},sphere:{scale:.2,colorscheme:"grayCarbon"}});
 if(!st.showH)viewer.setStyle({elem:"H"},{});
 if(st.mode==="surface"){
   viewer.addSurface($3Dmol.SurfaceType.VDW,{opacity:st.opacity,colorfunc:(atom)=>col(val3d(D.atoms[atom.index],k),k)},{},{});
 }
 drawOverlay()}
function drawOverlay(){
 viewer.removeAllShapes();viewer.removeAllLabels();
 const k=st.kind;
 if(st.mode==="iso"&&D.cubes[k]){const iv=Math.pow(10,st.iso),c=D.cubes[k];/* volumes are shapes: re-add */
   if(isDiv(k)){viewer.addVolumetricData(c,"cube",{isoval:iv,color:DIV[st.palette][4],opacity:st.opacity,smoothness:3});
     viewer.addVolumetricData(c,"cube",{isoval:-iv,color:DIV[st.palette][0],opacity:st.opacity,smoothness:3})}
   else{viewer.addVolumetricData(c,"cube",{isoval:iv,color:SEQ[st.palette][3],opacity:st.opacity,smoothness:3});
     viewer.addVolumetricData(c,"cube",{isoval:-iv,color:"#7aa6d6",opacity:st.opacity*.6,smoothness:3})}}
 if(st.mode==="spheres"){D.atoms.filter(a=>a.heavy&&a.site[k]!=null).forEach(a=>{const r=rel(a.site[k],k);if(r<.06)return;
   viewer.addSphere({center:{x:a.xyz[0],y:a.xyz[1],z:a.xyz[2]},radius:.32+.8*r,color:col(a.site[k],k),opacity:.78})})}
 const focus=st.hover??st.sel;
 if(focus!=null){const a=D.atoms[focus];viewer.addSphere({center:{x:a.xyz[0],y:a.xyz[1],z:a.xyz[2]},radius:.55,color:"#ffcc33",opacity:.55})}
 if(st.labels){const ranked=siteVals(k).sort((p,q)=>isDiv(k)?Math.abs(q.v)-Math.abs(p.v):q.v-p.v).slice(0,3).map(o=>o.a);
   if(focus!=null&&!ranked.includes(D.atoms[focus]))ranked.push(D.atoms[focus]);
   ranked.forEach(a=>viewer.addLabel(`${a.label} ${fmt(a.site[k])}`,{position:{x:a.xyz[0],y:a.xyz[1],z:a.xyz[2]},
     fontSize:13,fontColor:"#111",backgroundColor:"#ffffff",backgroundOpacity:.85,borderThickness:1,borderColor:"#ddd",inFront:true}))}
 viewer.render()}
// ---------- legend + top3
function legend(){const k=st.kind,[lo,hi]=range(k),cs=isDiv(k)?DIV[st.palette]:SEQ[st.palette];
 $("#lgName").textContent=info(k).symbol+(isDiv(k)?" (− nucleophilic · + electrophilic)":"");
 $("#lgMin").textContent=fmt(lo);$("#lgMax").textContent=fmt(hi);$("#lgBar").style.background=`linear-gradient(90deg,${cs.join(",")})`;
 const r=siteVals(k).sort((p,q)=>isDiv(k)?p.v-q.v:q.v-p.v).slice(0,3);
 $("#top3").innerHTML=`<b>${info(k).title}:</b> `+r.map(o=>`<span class="pill" style="background:${col(o.v,k)};color:${rel(o.v,k)>.55?"#fff":"#222"}">${o.a.label} ${fmt(o.v)}</span>`).join("")+
   (isDiv(k)?` <span style="color:#777">(most nucleophilic first)</span>`:"")}
// ---------- bar chart
function bars(){const k=st.kind,data=siteVals(k).sort((p,q)=>q.v-p.v),W=420,rowH=22,pad=54,H=data.length*rowH+16;
 const[lo,hi]=range(k),x0=isDiv(k)?pad+(W-pad-14)/2:pad,sc=v=>isDiv(k)?(v/hi)*(W-pad-14)/2:((v-Math.min(0,lo))/((hi-Math.min(0,lo))||1))*(W-pad-60);
 let s=`<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" font-family="-apple-system,Segoe UI,Arial" font-size="12">`;
 if(isDiv(k))s+=`<line x1="${x0}" x2="${x0}" y1="4" y2="${H-6}" stroke="#bbb"/>`;
 data.forEach((o,i)=>{const y=8+i*rowH,w=sc(o.v),x=isDiv(k)&&w<0?x0+w:x0,hl=(st.hover===o.a.i||st.sel===o.a.i);
  s+=`<g data-i="${o.a.i}" style="cursor:pointer"><rect x="0" y="${y-3}" width="${W}" height="${rowH}" fill="${hl?"#fff1d6":"transparent"}"/>
  <text x="6" y="${y+12}" font-weight="${hl?700:500}">${o.a.label}</text>
  <rect x="${x}" y="${y}" width="${Math.max(1,Math.abs(w))}" height="${rowH-7}" rx="4" fill="${col(o.v,k)}" stroke="${hl?"#c88a00":"rgba(0,0,0,.12)"}"/>
  <text x="${isDiv(k)?(w<0?x-4:x+Math.abs(w)+4):x0+Math.abs(w)+5}" y="${y+12}" text-anchor="${isDiv(k)&&w<0?"end":"start"}" fill="#444" font-family="ui-monospace,Menlo,monospace">${fmt(o.v)}</text></g>`});
 $("#bars").innerHTML=s+"</svg>";
 $("#bars").querySelectorAll("g[data-i]").forEach(g=>{const i=+g.dataset.i;
  g.onmouseenter=e=>{setHover(i);showTip(D.atoms[i],e.clientX,e.clientY)};g.onmouseleave=()=>{setHover(null);hideTip()};
  g.onclick=()=>{st.sel=st.sel===i?null:i;linked()}})}
// ---------- 2D overlay
function draw2d(){const k=st.kind,host=$("#s2d");host.innerHTML=D.svg2d;const svg=host.querySelector("svg");
 svg.removeAttribute("width");svg.removeAttribute("height");const NS="http://www.w3.org/2000/svg",g=document.createElementNS(NS,"g");
 const lab=document.createElementNS(NS,"g");
 D.atoms.filter(a=>a.heavy).forEach(a=>{const c=D.coords2d[a.i];if(!c)return;const v=a.site[k];if(v==null)return;const r=rel(v,k),hl=(st.hover===a.i||st.sel===a.i);
  const ci=document.createElementNS(NS,"circle");ci.setAttribute("cx",c[0]);ci.setAttribute("cy",c[1]);ci.setAttribute("r",(11+17*Math.max(r,0)).toFixed(1));
  ci.setAttribute("fill",col(v,k));ci.setAttribute("fill-opacity",".78");ci.setAttribute("stroke",hl?"#c88a00":"none");ci.setAttribute("stroke-width","3");
  ci.dataset.i=a.i;ci.style.cursor="pointer";g.appendChild(ci);
  if(st.labels){const t=document.createElementNS(NS,"text");t.setAttribute("x",c[0]+14);t.setAttribute("y",c[1]-13);t.setAttribute("font-size","11.5");
   t.setAttribute("font-family","-apple-system,Segoe UI,Arial");t.setAttribute("fill","#333");t.setAttribute("paint-order","stroke");t.setAttribute("stroke","#fff");t.setAttribute("stroke-width","3");
   t.textContent=`${a.label} ${fmt(v)}`;lab.appendChild(t)}});
 svg.insertBefore(g,svg.firstChild);svg.appendChild(lab);
 g.querySelectorAll("circle").forEach(ci=>{const i=+ci.dataset.i;ci.onmouseenter=e=>{setHover(i);showTip(D.atoms[i],e.clientX,e.clientY)};
  ci.onmouseleave=()=>{setHover(null);hideTip()};ci.onclick=()=>{st.sel=st.sel===i?null:i;linked()}})}
// ---------- table
let sortKey=null,sortDir=-1;
function table(){const cols=["label",...D.kinds,"q_N"],names={label:"atom",q_N:"q(N)"};
 let rows=D.atoms.filter(a=>a.heavy);if(sortKey){rows=rows.slice().sort((p,q)=>{const a=sortKey==="label"?p.i:p.site[sortKey]??-1e9,b=sortKey==="label"?q.i:q.site[sortKey]??-1e9;return (a-b)*sortDir})}
 let h="<thead><tr>"+cols.map(c=>`<th data-c="${c}">${names[c]||info(c).symbol}${sortKey===c?(sortDir<0?" ▾":" ▴"):""}</th>`).join("")+"</tr></thead><tbody>";
 rows.forEach(a=>{h+=`<tr data-i="${a.i}" class="${(st.hover===a.i||st.sel===a.i)?"hl":""}">`+cols.map(c=>c==="label"?`<td><b>${a.label}</b>${a.nH?` <span style="color:#999">H${a.nH>1?a.nH:""}</span>`:""}</td>`:`<td style="${c===st.kind?`background:${col(a.site[c],c)}22`:""}">${fmt(a.site[c])}</td>`).join("")+"</tr>"});
 $("#tbl").innerHTML=h+"</tbody>";
 $("#tbl").querySelectorAll("th").forEach(th=>th.onclick=()=>{const c=th.dataset.c;sortDir=sortKey===c?-sortDir:-1;sortKey=c;table()});
 $("#tbl").querySelectorAll("tbody tr").forEach(tr=>{const i=+tr.dataset.i;tr.onmouseenter=()=>setHover(i,true);tr.onmouseleave=()=>setHover(null,true);
  tr.onclick=()=>{st.sel=st.sel===i?null:i;linked()}})}
// ---------- linking
let hvTimer=null;
function setHover(i,fromTable){if(st.hover===i)return;st.hover=i;clearTimeout(hvTimer);hvTimer=setTimeout(()=>{(st.mode==="iso"?drawOverlayLight:drawOverlay)();bars();draw2d();markRows()},30)}
function drawOverlayLight(){/* iso mode: keep volumes, only swap highlight + labels */
 viewer.removeAllLabels();if(window._hl){viewer.removeShape(window._hl);window._hl=null}
 const k=st.kind,focus=st.hover??st.sel;
 if(focus!=null){const a=D.atoms[focus];window._hl=viewer.addSphere({center:{x:a.xyz[0],y:a.xyz[1],z:a.xyz[2]},radius:.55,color:"#ffcc33",opacity:.55})}
 if(st.labels){const ranked=siteVals(k).sort((p,q)=>isDiv(k)?Math.abs(q.v)-Math.abs(p.v):q.v-p.v).slice(0,3).map(o=>o.a);
   if(focus!=null&&!ranked.includes(D.atoms[focus]))ranked.push(D.atoms[focus]);
   ranked.forEach(a=>viewer.addLabel(`${a.label} ${fmt(a.site[k])}`,{position:{x:a.xyz[0],y:a.xyz[1],z:a.xyz[2]},
     fontSize:13,fontColor:"#111",backgroundColor:"#ffffff",backgroundOpacity:.85,borderThickness:1,borderColor:"#ddd",inFront:true}))}
 viewer.render()}
function markRows(){$("#tbl").querySelectorAll("tbody tr").forEach(tr=>tr.classList.toggle("hl",+tr.dataset.i===st.hover||+tr.dataset.i===st.sel))}
function linked(){draw3d();bars();draw2d();table()}
function refresh(){document.querySelectorAll("#kindSeg button").forEach(b=>b.classList.toggle("on",b.dataset.k===st.kind));
 document.querySelectorAll("#modeSeg button").forEach(b=>{b.classList.toggle("on",b.dataset.m===st.mode);if(b.dataset.m==="iso")b.disabled=!D.cubes[st.kind]});
 $("#opSl").style.display=st.mode!=="spheres"?"inline-flex":"none";$("#isoSl").style.display=st.mode==="iso"?"inline-flex":"none";
 $("#isoV").textContent=Math.pow(10,st.iso).toFixed(4);legend();linked()}
// ---------- exports
function dl(name,href){const a=document.createElement("a");a.href=href;a.download=name;document.body.appendChild(a);a.click();a.remove()}
const base=(D.smiles||"molecule").replace(/[^A-Za-z0-9]+/g,"_").slice(0,40);
$("#png3d").onclick=()=>{const el=$("#viewer"),w=el.style.width,h=el.style.height,W=el.clientWidth,H=el.clientHeight,f=3;
 el.style.width=W*f+"px";el.style.height=H*f+"px";viewer.resize();viewer.render();
 const uri=viewer.pngURI();el.style.width=w;el.style.height=h;viewer.resize();viewer.render();dl(`${base}_${st.kind}_3d.png`,uri)};
function svgString(){const svg=$("#s2d svg").cloneNode(true);svg.setAttribute("xmlns","http://www.w3.org/2000/svg");
 const vb=svg.getAttribute("viewBox").split(" ").map(Number);svg.setAttribute("width",vb[2]);svg.setAttribute("height",vb[3]);
 const t=document.createElementNS("http://www.w3.org/2000/svg","text");t.setAttribute("x",12);t.setAttribute("y",vb[3]-10);t.setAttribute("font-size","12");
 t.setAttribute("font-family","Arial");t.setAttribute("fill","#555");t.textContent=`${info(st.kind).ascii} (${info(st.kind).short})`;svg.appendChild(t);
 return new XMLSerializer().serializeToString(svg)}
$("#svg2d").onclick=()=>dl(`${base}_${st.kind}_2d.svg`,"data:image/svg+xml;charset=utf-8,"+encodeURIComponent(svgString()));
$("#png2d").onclick=()=>{const s=svgString(),img=new Image(),vb=$("#s2d svg").getAttribute("viewBox").split(" ").map(Number),f=600/96;
 img.onload=()=>{const c=document.createElement("canvas");c.width=vb[2]*f;c.height=vb[3]*f;const x=c.getContext("2d");x.fillStyle="#fff";x.fillRect(0,0,c.width,c.height);
  x.drawImage(img,0,0,c.width,c.height);dl(`${base}_${st.kind}_2d_600dpi.png`,c.toDataURL("image/png"))};
 img.src="data:image/svg+xml;charset=utf-8,"+encodeURIComponent(s)};
$("#csv").onclick=()=>{const cols=["atom","index",...D.kinds,"q_N"];let s=cols.join(",")+"\n";
 D.atoms.filter(a=>a.heavy).forEach(a=>{s+=[a.label,a.i+1,...D.kinds.map(k=>a.site[k]??""),a.site.q_N??""].join(",")+"\n"});
 dl(`${base}_fukui.csv`,"data:text/csv;charset=utf-8,"+encodeURIComponent(s))};
viewer.zoomTo();viewer.zoom(Z);
if(!Object.keys(D.cubes).length)document.querySelector('#modeSeg button[data-m="iso"]').title="Isosurfaces need the DFT engine (fukuimap dft …)";
refresh();
</script></body></html>
"""
