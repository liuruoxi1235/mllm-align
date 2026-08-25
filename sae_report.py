"""Self-contained HTML report for the SAE probe. No CDN, no plotting library.

Chart design notes (why it looks the way it does):

* The six scatters plot -distance on x (larger x = codes are CLOSER), so the expected
  "closer when more competent" relationship shows as a positive slope. Each carries an OLS
  best-fit line and R^2 over the currently visible points.
* Language is encoded on a SEQUENTIAL blue ramp, ordered by each language's mean competence,
  not on a categorical palette. With 19 languages a categorical encoding is not available --
  for scatter forms the validated categorical palette caps at three slots, and a 19-hue rainbow
  is exactly the anti-pattern. Ordering the ramp by competence turns the color channel into
  information: if low-resource languages cluster at high distance, that gradient is visible.
* Identity never rests on color alone: a language filter, a legend with the code in text ink, a
  hover tooltip, and the per-language rho table as the table view.
* All four feature heatmaps are shown at once. (a) mean activation on English, (b) mean activation
  on both languages, and (c) mean |EN - target| per pair (absolute value taken per pair before
  averaging, so opposite-sign differences do not cancel) are all non-negative and share the
  sequential blue scale, colored by per-map percentile (rank) because the raw activations are
  extremely skewed -- a linear scale is dominated by a few outliers and washes the board out to
  near-white. (d) = (b) - (c) is signed, so it keeps a diverging blue<->red scale with a gray
  midpoint (red = negative), clipped at the 99th percentile of |value|.
* rho and the plots are both expressed as -distance (proximity), so positive = good everywhere.
"""

import json
import os
from typing import List

import numpy as np

DIST_KEYS = [
    ("d_sae_all", "SAE distance (all dims)"),
    ("d_sae_masked", "SAE distance (language-agnostic dims)"),
    ("d_raw", "Raw hidden-state distance"),
]
COMP_KEYS = [
    ("s_logprob", "Token-normalized logprob of the translation"),
    ("s_gap", "Competence gap (relative information gain)"),
]


def comp_keys_for(cfg) -> list:
    """The competence axes for this run. MASSIVE has no translation probe, so no s_gap analog --
    only the in-language completion logprob -- and the scatter grid collapses to 3 plots."""
    if getattr(cfg, "is_massive", False):
        return [("s_logprob", "Completion logprob ÷ EN length")]
    return COMP_KEYS


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    try:
        from scipy.stats import spearmanr
        r = spearmanr(x, y).statistic
    except Exception:                      # rank-transform + Pearson is the same thing
        rx = np.argsort(np.argsort(x)).astype(float)
        ry = np.argsort(np.argsort(y)).astype(float)
        if rx.std() == 0 or ry.std() == 0:
            return float("nan")
        r = float(np.corrcoef(rx, ry)[0, 1])
    return float(r) if r == r else float("nan")


def build_arm_payload(bundle: dict, stats: dict, labels: dict, cfg) -> dict:
    rows = bundle["rows"]
    langs_present = sorted({r["lang"] for r in rows})
    comp_key = "s_gap" if cfg.competence_mode == "gap" else "s_logprob"
    ck_list = comp_keys_for(cfg)

    # order languages by mean competence -> that ordering drives the sequential color ramp
    lang_mean = {l: float(np.mean([r[comp_key] for r in rows if r["lang"] == l]))
                 for l in langs_present}
    lang_order = sorted(langs_present, key=lambda l: lang_mean[l])
    lang_idx = {l: i for i, l in enumerate(lang_order)}

    def col(k):
        return [round(float(r[k]), 6) for r in rows]

    # rho is computed on -distance (proximity) so positive = "closer when more competent" = good,
    # matching the flipped scatter axis.
    rho_pooled, rho_lang = {}, {l: {} for l in lang_order}
    for dk, _ in DIST_KEYS:
        for ck, _ in ck_list:
            xs = -np.array([r[dk] for r in rows], dtype=float)
            ys = np.array([r[ck] for r in rows], dtype=float)
            rho_pooled[f"{dk}|{ck}"] = round(_spearman(xs, ys), 4)
            for l in lang_order:
                m = np.array([r["lang"] == l for r in rows])
                rho_lang[l][f"{dk}|{ck}"] = round(_spearman(xs[m], ys[m]), 4)

    def heat(a):
        return [round(float(v), 7) for v in a]

    payload = {
        "label": bundle["label"],
        "sae_key": bundle["arm"].sae_key,
        "layer": bundle["arm"].layer,
        "model": bundle["arm"].resolved_model(),
        "d_sae": bundle["d_sae"],
        "d_model": bundle["d_model"],
        "n_records": len(rows),
        "n_used_for_stats": stats["n_keep"],
        "lang_order": lang_order,
        "lang_mean": {l: round(lang_mean[l], 5) for l in lang_order},
        "lang_n": {l: int(sum(1 for r in rows if r["lang"] == l)) for l in lang_order},
        "points": {
            "lang": [lang_idx[r["lang"]] for r in rows],
            **{k: col(k) for k, _ in DIST_KEYS},
            **{k: col(k) for k, _ in ck_list},
            "l0_en": col("l0_en"), "l0_tgt": col("l0_tgt"),
            "fvu_en": col("fvu_en"), "fvu_tgt": col("fvu_tgt"),
        },
        "texts": {
            "en": [r["en_text"][:400] for r in rows],
            "tgt": [r["tgt_text"][:400] for r in rows],
        },
        "rho": {"pooled": rho_pooled, "per_lang": rho_lang},
        "heat": {
            "mean_en": heat(stats["mean_en"]),
            "mean_both": heat(stats["mean_both"]),
            "mean_diff": heat(stats["mean_diff"]),
            "b_minus_c": heat(stats["b_minus_c"]),
        },
        "specific": sorted(int(r["index"]) for r in labels["language_specific"]),
        "n_specific": len(labels["language_specific"]),
        "nu_cut": labels["meta"]["thresholds"]["nu_cut"],
    }

    # MASSIVE: per-language slot F1 (micro, pooled over the language's records) alongside the mean
    # of each distance-to-English, for the F1-vs-distance panels.
    if getattr(cfg, "is_massive", False):
        from .massive_scoring import parse_completion, score_dataset
        massive = {}
        for l in lang_order:
            lr = [r for r in rows if r["lang"] == l]
            if not lr:
                continue
            golds = [(None, r["annot_utt"]) for r in lr]
            preds = [parse_completion(r.get("gen_pred", ""), "paper") for r in lr]
            massive[l] = {
                "f1": round(float(score_dataset(golds, preds)["slot_f1"]), 4),
                "d_sae_all": round(float(np.mean([r["d_sae_all"] for r in lr])), 6),
                "d_sae_masked": round(float(np.mean([r["d_sae_masked"] for r in lr])), 6),
                "d_raw": round(float(np.mean([r["d_raw"] for r in lr])), 6),
                "n": len(lr),
            }
        payload["massive"] = massive
    return payload


def render(arms: List[dict], cfg, path: str) -> None:
    data = {
        "arms": arms,
        "dist_keys": DIST_KEYS,
        "comp_keys": comp_keys_for(cfg),
        "meta": {
            "pooling": cfg.pooling,
            "competence_mode": cfg.competence_mode,
            "n_records": cfg.n_records,
            "split": cfg.split,
            "languages": cfg.languages,
            "competence_quantile": cfg.competence_quantile,
            "nu_percentile": cfg.nu_percentile,
            "en_null_fdr_q": cfg.en_null_fdr_q,
            "is_massive": getattr(cfg, "is_massive", False),
        },
    }
    html = _TEMPLATE.replace("__DATA__", json.dumps(data))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write(html)


_TEMPLATE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>SAE probe</title>
<style>
:root{
  color-scheme: light;
  --page:#f9f9f7; --surface:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --ink3:#83827c;
  --rule:#e0dfda; --accent:#2a78d6; --pos:#2a78d6; --neg:#d03b3b; --mid:#f0efec; --dim:#c9c8c2;
}
@media (prefers-color-scheme: dark){ :root:not([data-theme="light"]){
  color-scheme: dark;
  --page:#0d0d0d; --surface:#1a1a19; --ink:#ffffff; --ink2:#c3c2b7; --ink3:#8a8980;
  --rule:#33322f; --accent:#3987e5; --pos:#3987e5; --neg:#e66767; --mid:#383835; --dim:#4a4945;
}}
:root[data-theme="dark"]{
  color-scheme: dark;
  --page:#0d0d0d; --surface:#1a1a19; --ink:#ffffff; --ink2:#c3c2b7; --ink3:#8a8980;
  --rule:#33322f; --accent:#3987e5; --pos:#3987e5; --neg:#e66767; --mid:#383835; --dim:#4a4945;
}
*{box-sizing:border-box}
body{background:var(--page);color:var(--ink);margin:0;padding:24px 28px 80px;
  font:14px/1.55 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif}
h1{font-size:21px;margin:0 0 6px;letter-spacing:-.01em}
h2{font-size:15px;margin:30px 0 10px;letter-spacing:-.01em}
.sub{color:var(--ink2);margin:0 0 18px;max-width:82ch}
.controls{display:flex;gap:18px;flex-wrap:wrap;align-items:flex-end;
  background:var(--surface);border:1px solid var(--rule);border-radius:8px;padding:12px 14px;margin-bottom:20px}
label{display:block;font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:var(--ink3);margin-bottom:4px}
select{font:13px inherit;padding:5px 8px;background:var(--surface);color:var(--ink);
  border:1px solid var(--rule);border-radius:5px;min-width:180px}
.chk{display:flex;align-items:center;gap:7px;font-size:13px;color:var(--ink2);padding-bottom:6px}
.chk input{width:15px;height:15px}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}
.card{background:var(--surface);border:1px solid var(--rule);border-radius:8px;padding:10px 12px}
.card h3{font-size:12.5px;margin:0 0 2px;font-weight:600;display:flex;justify-content:space-between;gap:8px;align-items:baseline}
.card h3 .r2{font-weight:600;color:var(--accent);font-variant-numeric:tabular-nums;font-size:11.5px}
.card .ax{font-size:11px;color:var(--ink3);margin:0 0 6px}
canvas{display:block;cursor:crosshair}
#plots canvas{width:100%;height:auto}
table{border-collapse:collapse;width:100%;font-size:12.5px;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:5px 9px;border-bottom:1px solid var(--rule);white-space:nowrap}
th:first-child,td:first-child{text-align:left}
thead th{font-size:10.5px;text-transform:uppercase;letter-spacing:.06em;color:var(--ink3);font-weight:600}
tbody tr:hover{background:var(--mid)}
.wrap{overflow-x:auto;border:1px solid var(--rule);border-radius:8px;background:var(--surface)}
.legend{display:flex;flex-wrap:wrap;gap:5px 12px;margin:8px 0 0;font-size:11.5px;color:var(--ink2)}
.legend span{display:inline-flex;align-items:center;gap:5px}
.legend i{width:11px;height:11px;border-radius:2px;display:inline-block;border:1px solid rgba(128,128,128,.35)}
#heats{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:16px}
.hcard{background:var(--surface);border:1px solid var(--rule);border-radius:8px;padding:10px 12px}
.hcard h3{font-size:12.5px;margin:0 0 6px;font-weight:600;display:flex;justify-content:space-between;align-items:center;gap:10px}
.hscroll{overflow:auto;max-height:74vh;border:1px solid var(--rule);border-radius:4px}
.hcard canvas{image-rendering:pixelated}
.bar{display:inline-flex;align-items:center;gap:3px;font-size:10.5px;color:var(--ink3);font-weight:400}
.bar i{width:12px;height:12px;border-radius:2px;display:inline-block;border:1px solid rgba(128,128,128,.3)}
#detail{margin-top:14px;background:var(--surface);border:1px solid var(--rule);border-radius:8px;
  padding:12px 14px;font-size:13px;display:none}
#detail .k{color:var(--ink3);font-size:11px;text-transform:uppercase;letter-spacing:.07em}
#detail .t{margin-top:7px;line-height:1.6}
#tip{position:fixed;pointer-events:none;background:var(--surface);border:1px solid var(--rule);
  border-radius:6px;padding:6px 9px;font-size:12px;display:none;z-index:9;
  box-shadow:0 2px 10px rgba(0,0,0,.16);font-variant-numeric:tabular-nums;max-width:340px}
.note{font-size:12px;color:var(--ink3);margin-top:6px}
.kpi{display:flex;gap:22px;flex-wrap:wrap;margin-bottom:6px;font-size:12.5px;color:var(--ink2)}
.kpi b{color:var(--ink);font-variant-numeric:tabular-nums}
</style></head><body>
<h1>SAE probe &mdash; does code proximity track competence?</h1>
<p class="sub">Each point is one parallel sentence pair. The <b>y</b> axis is how well the model
translates that sentence into English; the <b>x</b> axis is <b>&minus;distance</b> between the two
languages' representations, so <b>further right = codes are closer</b>. If SAE proximity carries a
competence signal the cloud slopes up &mdash; each plot shows its best-fit line and R&sup2;, and the
masked plots say whether dropping language-specific dimensions helps.</p>

<div class="controls">
  <div><label for="arm">SAE arm</label><select id="arm"></select></div>
  <div><label for="lang">Highlight language</label><select id="lang"></select></div>
  <div class="chk"><input type="checkbox" id="hl" checked><label for="hl" style="margin:0;text-transform:none;letter-spacing:0;font-size:13px;color:var(--ink2)">Outline language-specific features</label></div>
</div>

<div class="kpi" id="kpi"></div>
<div class="grid" id="plots"></div>
<div class="legend" id="legend"></div>
<p class="note">Color encodes the target language, ordered by that language's mean competence
(light = least competent, dark = most). Use the filter to isolate one language; the best-fit line
and R&sup2; then refit to the visible points.</p>

<div id="detail"></div>

<div id="f1section" style="display:none">
  <h2>Task competence vs. distance to English &mdash; per language</h2>
  <p class="sub">One point per language. <b>x</b> = that language's mean distance to English
  (further right = farther); <b>y</b> = MASSIVE slot&nbsp;F1. If SAE proximity tracks task
  competence the cloud slopes <b>down</b> (closer &rarr; higher F1). Each card shows its OLS
  best-fit, R&sup2;, and Spearman &rho; over the language points.</p>
  <div class="grid" id="f1plots"></div>
</div>

<h2>Spearman &rho; (&minus;distance vs competence) &mdash; the kill/pass readout</h2>
<div class="wrap"><table id="rho"></table></div>
<p class="note">Positive = codes are closer when the model is more competent (the good direction).
A masked &rho; above the all-dims &rho; means the language-agnostic subspace is a cleaner signal
than the full code &mdash; the premise behind restricting the reward to it.</p>

<h2>Feature heatmaps &mdash; each of the <span id="dsae-label"></span> features as a cell</h2>
<p class="note" id="heatkey"></p>
<div id="heats"></div>

<div id="tip"></div>
<script>
const D = __DATA__;
const $ = s => document.querySelector(s);
const cssv = n => getComputedStyle(document.body).getPropertyValue(n).trim();

/* documented validated sequential blue ramp, 100..700 */
const RAMP = ["#cde2fb","#b7d3f6","#9ec5f4","#86b6ef","#6da7ec","#5598e7","#3987e5",
              "#2a78d6","#256abf","#1c5cab","#184f95","#104281","#0d366b"];
const isDark = () => (matchMedia("(prefers-color-scheme: dark)").matches
                      && document.documentElement.dataset.theme !== "light")
                     || document.documentElement.dataset.theme === "dark";
const clamp01 = v => Math.max(0, Math.min(1, v));
function hex2rgb(h){ return [1,3,5].map(i=>parseInt(h.slice(i,i+2),16)); }
function lerp(a,b,f){ return a.map((v,k)=>Math.round(v+(b[k]-v)*f)); }
function rampAt(idx){ idx=Math.max(0,Math.min(12,idx)); const i=Math.floor(idx),f=idx-i;
  return `rgb(${lerp(hex2rgb(RAMP[i]),hex2rgb(RAMP[Math.min(i+1,12)]),f).join(",")})`; }
function rampColor(t){ const lo=isDark()?0:3, hi=isDark()?10:12; return rampAt(lo+clamp01(t)*(hi-lo)); }  // scatter langs (ordinal band, >=2:1)
function rampFull(t){ t=clamp01(t); return rampAt(isDark()? (1-t)*12 : t*12); }   // heatmap: low recedes into surface, high pops
function divColor(v, M){ const t=M>0?Math.max(-1,Math.min(1,v/M)):0;              // (d) only: signed, gray midpoint
  const mid=hex2rgb(isDark()?"#383835":"#f0efec");
  const pole=hex2rgb(t>=0 ? (isDark()?"#3987e5":"#2a78d6") : (isDark()?"#e66767":"#d03b3b"));
  return `rgb(${lerp(mid,pole,Math.abs(t)).join(",")})`; }
function quantile(sorted, q){ if(!sorted.length) return 0;
  const i=(sorted.length-1)*q, lo=Math.floor(i), hi=Math.ceil(i);
  return sorted[lo]+(sorted[hi]-sorted[lo])*(i-lo); }
function ranks01(vals){ const n=vals.length, idx=Array.from({length:n},(_,i)=>i);
  idx.sort((a,b)=>vals[a]-vals[b]); const r=new Float64Array(n);
  for(let k=0;k<n;k++) r[idx[k]]= n>1? k/(n-1) : 0.5; return r; }
function fit(xs, ys){ const n=xs.length; if(n<2) return null;
  let sx=0,sy=0; for(let i=0;i<n;i++){sx+=xs[i];sy+=ys[i];}
  const mx=sx/n,my=sy/n; let sxx=0,sxy=0,syy=0;
  for(let i=0;i<n;i++){const dx=xs[i]-mx,dy=ys[i]-my; sxx+=dx*dx; sxy+=dx*dy; syy+=dy*dy;}
  if(sxx<=0||syy<=0) return null;
  return {a:my-(sxy/sxx)*mx, b:sxy/sxx, r2:(sxy*sxy)/(sxx*syy)}; }
function nice(v){ return Math.abs(v)>=1000||(Math.abs(v)<0.01&&v!==0) ? v.toExponential(1) : (+v).toFixed(3); }

const DPR = Math.min(2, devicePixelRatio||1);
let arm = D.arms[0], selLang = "__all__";

/* ---------- controls ---------- */
$("#arm").innerHTML = D.arms.map((a,i)=>`<option value="${i}">${a.label}</option>`).join("");
$("#arm").onchange = e => { arm = D.arms[+e.target.value]; buildLangs(); rebuild(); };
function buildLangs(){
  $("#lang").innerHTML = `<option value="__all__">All languages</option>` +
    arm.lang_order.map(l=>`<option value="${l}">${l} &nbsp; (n=${arm.lang_n[l]})</option>`).join("");
  $("#lang").value = (selLang!=="__all__" && arm.lang_order.includes(selLang)) ? selLang : (selLang="__all__");
}
$("#lang").onchange = e => { selLang = e.target.value; drawAllScatter(); };
$("#hl").onchange = buildHeats;

/* ---------- scatter ---------- */
function drawScatter(cv, xk, yk){
  const P = arm.points, n = P.lang.length;
  const W = cv.clientWidth||520, H = 260;
  cv.width = W*DPR; cv.height = H*DPR; cv.style.height = H+"px";
  const g = cv.getContext("2d"); g.setTransform(DPR,0,0,DPR,0,0); g.clearRect(0,0,W,H);
  const L=54,R=12,T=12,B=34, pw=W-L-R, ph=H-T-B;
  const nx=new Array(n); for(let i=0;i<n;i++) nx[i] = -P[xk][i];   // x = -distance
  const ys=P[yk];
  let x0=Infinity,x1=-Infinity,y0=Infinity,y1=-Infinity;          // extents over ALL points (stable)
  for(let i=0;i<n;i++){ if(nx[i]<x0)x0=nx[i]; if(nx[i]>x1)x1=nx[i]; if(ys[i]<y0)y0=ys[i]; if(ys[i]>y1)y1=ys[i]; }
  const px=(x1-x0)*0.04||1, py=(y1-y0)*0.04||1; x0-=px;x1+=px;y0-=py; y1=(y1<=0)?0:y1+py;  // cap at 0 for logprob-style axes (no data > 0)
  const X=v=>L+(v-x0)/(x1-x0)*pw, Y=v=>T+ph-(v-y0)/(y1-y0)*ph;

  g.strokeStyle=cssv("--rule"); g.fillStyle=cssv("--ink3"); g.lineWidth=1;
  g.font="10px -apple-system,Segoe UI,Roboto,sans-serif";
  for(let i=0;i<=4;i++){
    const yy=T+ph*i/4, xx=L+pw*i/4;
    g.globalAlpha=.5; g.beginPath(); g.moveTo(L,yy); g.lineTo(L+pw,yy); g.stroke(); g.globalAlpha=1;
    g.textAlign="right"; g.textBaseline="middle"; g.fillText(nice(y1-(y1-y0)*i/4), L-6, yy);
    g.textAlign="center"; g.textBaseline="top";  g.fillText(nice(x0+(x1-x0)*i/4), xx, T+ph+7);
  }
  const nL=Math.max(arm.lang_order.length-1,1);
  const onx=[], ony=[];
  for(let i=0;i<n;i++){
    const l=arm.lang_order[P.lang[i]], on = selLang==="__all__"||l===selLang;
    if(on){ onx.push(nx[i]); ony.push(ys[i]); }
    g.globalAlpha = on?.72:.09;
    g.fillStyle = on ? (selLang==="__all__" ? rampColor(P.lang[i]/nL) : cssv("--accent")) : cssv("--dim");
    g.beginPath(); g.arc(X(nx[i]), Y(ys[i]), on?3.1:2.1, 0, 6.2832); g.fill();
  }
  g.globalAlpha=1;
  const f=fit(onx,ony), card=cv.closest(".card"), r2el=card&&card.querySelector(".r2");
  if(f){
    g.save(); g.beginPath(); g.rect(L,T,pw,ph); g.clip();
    g.strokeStyle=cssv("--ink"); g.lineWidth=1.8; g.globalAlpha=.8;
    g.beginPath(); g.moveTo(X(x0), Y(f.a+f.b*x0)); g.lineTo(X(x1), Y(f.a+f.b*x1)); g.stroke();
    g.restore(); g.globalAlpha=1;
    if(r2el) r2el.textContent = `R² = ${f.r2.toFixed(3)} (n=${onx.length})`;
  } else if(r2el){ r2el.textContent = "R² —"; }
  cv._hit = {X,Y,nx,ys,n};
}

function buildPlots(){
  $("#plots").innerHTML = D.dist_keys.map(([dk,dl]) =>
    D.comp_keys.map(([ck,cl]) =>
      `<div class="card"><h3><span>${dl}</span><span class="r2"></span></h3>
       <p class="ax">x: &minus;distance (right = closer) &nbsp;&middot;&nbsp; y: ${cl}</p>
       <canvas data-x="${dk}" data-y="${ck}"></canvas></div>`).join("")).join("");
  document.querySelectorAll("#plots canvas").forEach(cv=>{
    cv.addEventListener("mousemove", ev=>hover(cv,ev));
    cv.addEventListener("mouseleave", ()=>$("#tip").style.display="none");
    cv.addEventListener("click", ev=>{ const i=pick(cv,ev); if(i>=0) detail(i); });
  });
}
function pick(cv, ev){
  const h=cv._hit; if(!h) return -1;
  const r=cv.getBoundingClientRect(), mx=ev.clientX-r.left, my=ev.clientY-r.top;
  let best=-1, bd=100;
  for(let i=0;i<h.n;i++){
    const l=arm.lang_order[arm.points.lang[i]];
    if(!(selLang==="__all__"||l===selLang)) continue;
    const d=(h.X(h.nx[i])-mx)**2+(h.Y(h.ys[i])-my)**2;
    if(d<bd){bd=d;best=i;}
  }
  return best;
}
function hover(cv, ev){
  const i=pick(cv,ev), tip=$("#tip");
  if(i<0){ tip.style.display="none"; return; }
  const P=arm.points, xk=cv.dataset.x, yk=cv.dataset.y;
  tip.innerHTML = `<b>${arm.lang_order[P.lang[i]]}</b> &nbsp; ${xk}=${nice(P[xk][i])}
     &nbsp; ${yk}=${nice(P[yk][i])}<br>L0 ${P.l0_en[i]}/${P.l0_tgt[i]} &nbsp;
     FVU ${nice(P.fvu_en[i])}/${nice(P.fvu_tgt[i])}<br>
     <span style="color:var(--ink3)">${arm.texts.tgt[i].slice(0,70)}</span>`;
  tip.style.display="block";
  tip.style.left=Math.min(innerWidth-350, ev.clientX+14)+"px";
  tip.style.top=(ev.clientY+14)+"px";
}
function detail(i){
  const P=arm.points, d=$("#detail");
  d.style.display="block";
  d.innerHTML = `<span class="k">record ${i} &nbsp;&middot;&nbsp; ${arm.lang_order[P.lang[i]]}</span>
    <div class="t"><b>EN</b> ${arm.texts.en[i]}</div>
    <div class="t"><b>${arm.lang_order[P.lang[i]].toUpperCase()}</b> ${arm.texts.tgt[i]}</div>
    <div class="t" style="color:var(--ink2)">
      d(all) <b>${nice(P.d_sae_all[i])}</b> &nbsp; d(masked) <b>${nice(P.d_sae_masked[i])}</b> &nbsp;
      d(raw) <b>${nice(P.d_raw[i])}</b><br>
      logprob <b>${nice(P.s_logprob[i])}</b>${P.s_gap? ` &nbsp; gap <b>${nice(P.s_gap[i])}</b>`:``} &nbsp;
      L0 <b>${P.l0_en[i]}</b>/<b>${P.l0_tgt[i]}</b> &nbsp;
      FVU <b>${nice(P.fvu_en[i])}</b>/<b>${nice(P.fvu_tgt[i])}</b></div>`;
}

/* ---------- rho table ---------- */
function buildRho(){
  const cols=[]; D.dist_keys.forEach(([dk])=>D.comp_keys.forEach(([ck])=>cols.push(dk+"|"+ck)));
  let h = `<thead><tr><th rowspan="2">Language</th><th rowspan="2">n</th>` +
    D.dist_keys.map(([,dl])=>`<th colspan="2">${dl}</th>`).join("") + `</tr><tr>` +
    D.dist_keys.map(()=>D.comp_keys.map(([,cl])=>`<th>${cl.split(" ")[0]}</th>`).join("")).join("") +
    `</tr></thead><tbody>`;
  const row=(name,n,get)=>`<tr><td>${name}</td><td>${n}</td>` +
    cols.map(c=>{const v=get(c); return `<td>${v==null||isNaN(v)?"&mdash;":v.toFixed(3)}</td>`;}).join("")+`</tr>`;
  h += row("<b>Pooled</b>", arm.n_records, k=>arm.rho.pooled[k]);
  arm.lang_order.forEach(l=>{ h += row(l, arm.lang_n[l], k=>arm.rho.per_lang[l][k]); });
  $("#rho").innerHTML = h + "</tbody>";
}

/* ---------- heatmaps (all four at once) ----------
   (a),(b) activations and (c) mean |EN-target| are non-negative (the abs is taken per pair in
   feature_statistics) -> the same sequential blue scale (per-map percentile). (d) is signed -> a
   diverging blue<->red scale. Fields: key, title, diverging. */
const HEATS = [["mean_en","(a) mean activation · English inputs",false],
               ["mean_both","(b) mean activation · both languages",false],
               ["mean_diff","(c) mean |EN − target| per pair",false],
               ["b_minus_c","(d) (b) − (c) · signed",true]];
function swSeq(){ return `<span class="bar">low <i style="background:${rampFull(0)}"></i>`+
  `<i style="background:${rampFull(.33)}"></i><i style="background:${rampFull(.66)}"></i>`+
  `<i style="background:${rampFull(1)}"></i> high</span>`; }
function swDiv(){ return `<span class="bar"><i style="background:${divColor(-1,1)}"></i>`+
  `<i style="background:${divColor(0,1)}"></i><i style="background:${divColor(1,1)}"></i> &minus;&thinsp;0&thinsp;+</span>`; }

function buildHeats(){
  const grid=$("#heats"); grid.innerHTML="";
  const outline=$("#hl").checked, specSet=new Set(arm.specific);
  $("#heatkey").innerHTML = `(a), (b) and (c) are non-negative and share the sequential blue scale `+
    `(per-map percentile, low&rarr;high); (d) is signed and uses a diverging blue&harr;red scale `+
    `(red = negative), clipped at the 99th percentile of |value|.`;
  for(const [key,title,div] of HEATS){
    const vals=arm.heat[key], d=vals.length, side=Math.ceil(Math.sqrt(d));
    const CELL=Math.max(4, Math.min(7, Math.floor(1500/side)));           // >=4 so an inset border can't cover the cell
    const card=document.createElement("div"); card.className="hcard";
    card.innerHTML=`<h3><span>${title}</span>${div?swDiv():swSeq()}</h3>`+
      `<div class="hscroll"><canvas></canvas></div><p class="note"></p>`;
    grid.appendChild(card);
    const cv=card.querySelector("canvas");
    cv.width=side*CELL*DPR; cv.height=side*CELL*DPR;
    cv.style.width=(side*CELL)+"px"; cv.style.height=(side*CELL)+"px";
    const g=cv.getContext("2d"); g.setTransform(DPR,0,0,DPR,0,0);

    let color, meta;
    if(div){                                     // diverging: linear, clipped at p99(|v|), anchored at 0
      const abss=Float64Array.from(vals,v=>Math.abs(v)).sort();
      let M=quantile(abss,0.99); if(!(M>0)) M=abss[abss.length-1]||1;
      color=i=>divColor(vals[i],M); meta=`diverging, clipped at |value| p99 = ${nice(M)}`;
    } else {                                     // sequential: percentile (rank) -> robust to extreme skew
      const r=ranks01(vals); color=i=>rampFull(r[i]); meta=`sequential, color = value percentile (rank)`;
    }
    for(let i=0;i<d;i++){ g.fillStyle=color(i); g.fillRect((i%side)*CELL, Math.floor(i/side)*CELL, CELL, CELL); }
    if(outline){                                 // inset 1px ring -> the cell's own color still shows through the center
      g.strokeStyle=cssv("--ink"); g.lineWidth=1; g.globalAlpha=.85;
      for(const i of arm.specific){ g.strokeRect((i%side)*CELL+0.75, Math.floor(i/side)*CELL+0.75, CELL-1.5, CELL-1.5); }
      g.globalAlpha=1;
    }
    let vlo=Infinity,vhi=-Infinity; for(const v of vals){ if(v<vlo)vlo=v; if(v>vhi)vhi=v; }
    card.querySelector(".note").innerHTML =
      `${d} features, ${side}×${side} grid, row-major. ${meta}. spans ${nice(vlo)}…${nice(vhi)}.` +
      (outline? ` Boxed = language-specific (${arm.n_specific}, &nu; cut ${arm.nu_cut}).`:``);
    cv.onmousemove=ev=>{
      const r=cv.getBoundingClientRect();
      const c=Math.floor((ev.clientX-r.left)/CELL), rw=Math.floor((ev.clientY-r.top)/CELL);
      const i=rw*side+c, tip=$("#tip");
      if(i<0||i>=d||c<0||c>=side){ tip.style.display="none"; return; }
      tip.innerHTML=`feature <b>${i}</b><br>value <b>${nice(vals[i])}</b>`+
        (specSet.has(i)?`<br><span style="color:var(--neg)">language-specific</span>`:"");
      tip.style.display="block";
      tip.style.left=Math.min(innerWidth-250, ev.clientX+14)+"px"; tip.style.top=(ev.clientY+14)+"px";
    };
    cv.onmouseleave=()=>$("#tip").style.display="none";
  }
}

/* ---------- legend + kpi ---------- */
function buildLegend(){
  const nL=Math.max(arm.lang_order.length-1,1);
  $("#legend").innerHTML = arm.lang_order.map((l,i)=>
    `<span><i style="background:${rampColor(i/nL)}"></i>${l} <span style="color:var(--ink3)">${arm.lang_mean[l]}</span></span>`
  ).join("");
  $("#kpi").innerHTML =
    `<span>SAE <b>${arm.sae_key}</b></span><span>layer <b>${arm.layer}</b></span>` +
    `<span>model <b>${arm.model}</b></span><span>d_sae <b>${arm.d_sae}</b></span>` +
    `<span>records <b>${arm.n_records}</b></span>` +
    `<span>language-specific features <b>${arm.n_specific}</b></span>` +
    `<span>pooling <b>${D.meta.pooling}</b></span>`;
  $("#dsae-label").textContent = arm.d_sae.toLocaleString();
}

/* ---------- per-language F1 vs distance (MASSIVE only) ----------
   One point per language: x = that language's MEAN distance to English (not flipped, so a good
   result slopes DOWN: closer -> higher F1), y = slot F1, colored by the competence ramp. */
function spearmanJS(xs, ys){
  const n=xs.length; if(n<3) return NaN;
  const rx=ranks01(xs), ry=ranks01(ys);
  let sx=0,sy=0; for(let i=0;i<n;i++){sx+=rx[i];sy+=ry[i];}
  const mx=sx/n,my=sy/n; let sxx=0,sxy=0,syy=0;
  for(let i=0;i<n;i++){const dx=rx[i]-mx,dy=ry[i]-my; sxx+=dx*dx; sxy+=dx*dy; syy+=dy*dy;}
  return (sxx>0&&syy>0)? sxy/Math.sqrt(sxx*syy) : NaN;
}
function buildF1Plots(){
  const sec=$("#f1section");
  if(!D.meta.is_massive || !arm.massive){ sec.style.display="none"; return; }
  sec.style.display="";
  $("#f1plots").innerHTML = D.dist_keys.map(([dk,dl])=>
    `<div class="card"><h3><span>${dl} vs F1</span><span class="r2"></span></h3>
     <p class="ax">x: mean ${dl} (right = farther) &nbsp;&middot;&nbsp; y: slot F1</p>
     <canvas data-dk="${dk}"></canvas></div>`).join("");
  document.querySelectorAll("#f1plots canvas").forEach(cv=>drawF1(cv));
}
function drawF1(cv){
  const dk=cv.dataset.dk, M=arm.massive;
  const langs=arm.lang_order.filter(l=>M[l] && M[l].n>0);
  const xs=langs.map(l=>M[l][dk]), ys=langs.map(l=>M[l].f1);
  const nL=Math.max(arm.lang_order.length-1,1);
  const W=cv.clientWidth||520, H=260;
  cv.width=W*DPR; cv.height=H*DPR; cv.style.height=H+"px";
  const g=cv.getContext("2d"); g.setTransform(DPR,0,0,DPR,0,0); g.clearRect(0,0,W,H);
  const L=54,R=12,T=12,B=34, pw=W-L-R, ph=H-T-B;
  const card=cv.closest(".card"), r2el=card&&card.querySelector(".r2");
  if(!xs.length){ if(r2el) r2el.textContent="—"; return; }
  let x0=Math.min(...xs), x1=Math.max(...xs), y0=Math.min(...ys), y1=Math.max(...ys);
  const px=(x1-x0)*0.08||1, py=(y1-y0)*0.08||1; x0-=px;x1+=px;y0-=py;y1+=py;
  const X=v=>L+(v-x0)/(x1-x0)*pw, Y=v=>T+ph-(v-y0)/(y1-y0)*ph;
  g.strokeStyle=cssv("--rule"); g.fillStyle=cssv("--ink3"); g.lineWidth=1;
  g.font="10px -apple-system,Segoe UI,Roboto,sans-serif";
  for(let i=0;i<=4;i++){
    const yy=T+ph*i/4, xx=L+pw*i/4;
    g.globalAlpha=.5; g.beginPath(); g.moveTo(L,yy); g.lineTo(L+pw,yy); g.stroke(); g.globalAlpha=1;
    g.textAlign="right"; g.textBaseline="middle"; g.fillText(nice(y1-(y1-y0)*i/4), L-6, yy);
    g.textAlign="center"; g.textBaseline="top"; g.fillText(nice(x0+(x1-x0)*i/4), xx, T+ph+7);
  }
  const f=fit(xs,ys);
  if(f){
    g.save(); g.beginPath(); g.rect(L,T,pw,ph); g.clip();
    g.strokeStyle=cssv("--ink"); g.lineWidth=1.8; g.globalAlpha=.8;
    g.beginPath(); g.moveTo(X(x0),Y(f.a+f.b*x0)); g.lineTo(X(x1),Y(f.a+f.b*x1)); g.stroke();
    g.restore(); g.globalAlpha=1;
  }
  for(let i=0;i<langs.length;i++){
    g.fillStyle=rampColor(arm.lang_order.indexOf(langs[i])/nL);
    g.beginPath(); g.arc(X(xs[i]),Y(ys[i]),3.6,0,6.2832); g.fill();
    g.fillStyle=cssv("--ink2"); g.textAlign="left"; g.textBaseline="middle";
    g.fillText(langs[i], X(xs[i])+5, Y(ys[i]));
  }
  const rho=spearmanJS(xs,ys);
  if(r2el) r2el.textContent = f? `R² = ${f.r2.toFixed(3)} · ρ = ${isNaN(rho)?"—":rho.toFixed(3)} (n=${langs.length})`
                               : `ρ = ${isNaN(rho)?"—":rho.toFixed(3)} (n=${langs.length})`;
}

/* ---------- orchestration ---------- */
function drawAllScatter(){ document.querySelectorAll("#plots canvas").forEach(cv=>drawScatter(cv,cv.dataset.x,cv.dataset.y)); }
function drawAllF1(){ document.querySelectorAll("#f1plots canvas").forEach(cv=>drawF1(cv)); }
function rebuild(){ buildKpiLegendEtc(); drawAllScatter(); buildF1Plots(); buildRho(); buildHeats(); }
function buildKpiLegendEtc(){ buildLegend(); }

if(D.meta.is_massive){
  const sub=$(".sub");
  if(sub) sub.innerHTML = `Each point is one MASSIVE utterance (target vs. English, matched by id). `+
    `The <b>y</b> axis is the model's in-language completion logprob (&divide; English completion `+
    `length); the <b>x</b> axis is <b>&minus;distance</b> between the two languages' <em>utterance</em> `+
    `encodings, so <b>further right = codes are closer</b>. A per-language section below plots slot `+
    `F1 against mean distance to English.`;
}

buildPlots(); buildLangs(); rebuild();
addEventListener("resize", ()=>{ drawAllScatter(); drawAllF1(); });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", rebuild);
</script></body></html>"""
