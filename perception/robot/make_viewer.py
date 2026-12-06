"""Build a self-contained 3D viewer page from faces3d.py outputs.

    python make_viewer.py OUT.html "Label=scan.json" ["Label2=scan2.json" ...] [--good scan.json] [--lo X --hi Y]
The colour scale runs from --lo (no colour) to --hi (full red). With --good, they come from a good brick painted the
same way: lo = its median persistent score, hi = its highest persistent score, so full red means "more anomalous than
anything on the good brick".
"""
import argparse, json
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("scans", nargs="+"); ap.add_argument("--good"); ap.add_argument("--lo", type=float); ap.add_argument("--hi", type=float)
a = ap.parse_args(); data = []
for s in a.scans:
    label, path = s.split("=", 1); d = json.load(open(path)); d["label"] = label; data.append(d)
vals = lambda d, key: np.array([x for f in d["faces"].values() for x in f.get(key, []) if x is not None], float)
lo, hi = a.lo, a.hi
if a.good:
    g = vals(json.load(open(a.good)), "persistent"); lo = float(np.percentile(g, 95)) if lo is None else lo; hi = float(g.max()) + 1.0 if hi is None else hi
if lo is None or hi is None:
    v = np.concatenate([vals(d, "persistent") for d in data]) if any("persistent" in f for d in data for f in d["faces"].values()) else np.array([0.0, 1.0])
    lo = float(np.median(v)) if lo is None else lo; hi = float(np.percentile(v, 99.5)) if hi is None else hi
PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Brick defect map</title><style>
body{margin:0;background:#15171b;color:#e8e8e8;font:15px system-ui,sans-serif;display:flex;flex-direction:column;align-items:center}
h1{font-size:18px;font-weight:600;margin:14px 0 4px}#bar{display:flex;gap:18px;flex-wrap:wrap;justify-content:center;margin:8px}
label{color:#aab}select{background:#262a31;color:#eee;border:1px solid #444;border-radius:6px;padding:5px 8px;font:inherit}
canvas{background:#1d2026;border-radius:8px;cursor:grab;touch-action:none}p{color:#9aa0a6;max-width:860px;text-align:center;margin:8px 12px}
#scale{width:260px;height:12px;border-radius:6px;background:linear-gradient(90deg,rgba(255,220,0,0),rgb(255,220,0) 35%,rgb(255,40,0))}#leg{display:flex;gap:10px;align-items:center;color:#aab;font-size:13px}b{color:#eee}
</style></head><body><h1>Brick defect map &mdash; anomaly seen on each face over the inspection turn</h1>
<div id="bar"><label>Scan <select id="scan"></select></label><label>Show <select id="layer">
<option value="persistent">Persistent anomaly (seen in most views)</option><option value="mean">Mean anomaly</option><option value="max">Highest in any one view</option><option value="photo">Photo only</option></select></label></div>
<canvas id="c" width="860" height="560"></canvas>
<div id="leg"><span>normal</span><div id="scale"></div><span>above anything on the good brick</span></div>
<p id="info"></p><p>Drag to turn the brick. Dark grey = that spot was never seen well enough (face on the table, hidden by the fingers, or frames where the brick model did not fit). Faces keep their name whatever way the brick lies: <b>studs</b>, <b>hollow</b>, walls <b>A&ndash;D</b>.</p>
<script>
const DATA=__DATA__,LO=__LO__,HI=__HI__;const cv=document.getElementById('c'),g=cv.getContext('2d'),ss=document.getElementById('scan'),ls=document.getElementById('layer');
DATA.forEach((d,i)=>ss.add(new Option(d.label,i)));let rx=0.6,ry=-0.75,drag=null;
const NRM={studs:[0,0,1],hollow:[0,0,-1],A:[1,0,0],B:[0,1,0],C:[-1,0,0],D:[0,-1,0]};
function base(d){ // turn the brick so the face that was on the table points down (screen +y), without mirroring it
  const n=NRM[Object.keys(d.roles).find(f=>d.roles[f]=='dessous')],u=n[2]!=0?[1,0,0]:[0,0,1],w=[u[1]*n[2]-u[2]*n[1],u[2]*n[0]-u[0]*n[2],u[0]*n[1]-u[1]*n[0]];
  return p=>[u[0]*p[0]+u[1]*p[1]+u[2]*p[2],n[0]*p[0]+n[1]*p[1]+n[2]*p[2],w[0]*p[0]+w[1]*p[1]+w[2]*p[2]];}
function rot(p){let c=Math.cos(ry),s=Math.sin(ry),x=p[0]*c+p[2]*s,z=-p[0]*s+p[2]*c,y=p[1];c=Math.cos(rx);s=Math.sin(rx);return[x,y*c-z*s,y*s+z*c];}
function proj(p){const k=9.5*170/(170+p[2]);return[430+p[0]*k,290+p[1]*k,p[2]];}
function draw(){const d=DATA[ss.value],B=base(d),layer=ls.value;g.clearRect(0,0,860,560);let faces=[];
  for(const [name,f] of Object.entries(d.faces)){const c=f.corners.map(p=>rot(B(p)));const m=c.reduce((a,p)=>a+p[2],0)/4;faces.push([m,name,f,c]);}
  faces.sort((a,b)=>b[0]-a[0]);
  for(const [m,name,f,c] of faces){const e1=[c[1][0]-c[0][0],c[1][1]-c[0][1],c[1][2]-c[0][2]],e2=[c[3][0]-c[0][0],c[3][1]-c[0][1],c[3][2]-c[0][2]];
    const P=c.map(proj);const cross=(P[1][0]-P[0][0])*(P[3][1]-P[0][1])-(P[1][1]-P[0][1])*(P[3][0]-P[0][0]);
    const pt=(u,v)=>proj([c[0][0]+u*e1[0]+v*e2[0],c[0][1]+u*e1[1]+v*e2[1],c[0][2]+u*e1[2]+v*e2[2]]);
    const vals=layer=='photo'?null:f[layer];
    for(let j=0;j<f.h;j++)for(let i=0;i<f.w;i++){const k=j*f.w+i;let r=52,gg=55,b=62;
      if(f.rgb&&f.seen[k]){r=f.rgb[3*k];gg=f.rgb[3*k+1];b=f.rgb[3*k+2];
        if(vals&&vals[k]!=null){let t=Math.max(0,Math.min(1,(vals[k]-LO)/(HI-LO)));const al=Math.min(1,t*1.6),hr=255,hg=220-180*Math.max(0,(t-0.35)/0.65),hb=0;r=r*(1-al)+hr*al;gg=gg*(1-al)+hg*al;b=b*(1-al)+hb*al;}}
      const a=pt(i/f.w,j/f.h),b2=pt((i+1)/f.w,j/f.h),c2=pt((i+1)/f.w,(j+1)/f.h),d2=pt(i/f.w,(j+1)/f.h);
      g.fillStyle=`rgb(${r|0},${gg|0},${b|0})`;g.strokeStyle=g.fillStyle;g.beginPath();g.moveTo(a[0],a[1]);g.lineTo(b2[0],b2[1]);g.lineTo(c2[0],c2[1]);g.lineTo(d2[0],d2[1]);g.closePath();g.fill();g.stroke();}
    g.strokeStyle='#0b0c0e';g.lineWidth=2;g.beginPath();P.forEach((p,i)=>i?g.lineTo(p[0],p[1]):g.moveTo(p[0],p[1]));g.closePath();g.stroke();g.lineWidth=1;
    if(name=='studs'){for(const sx of[-8,8])for(const sy of[-8,8])for(const z of[9.6,14.1]){g.strokeStyle='rgba(255,255,255,.55)';g.beginPath();for(let q=0;q<=24;q++){const an=q/24*6.2832,p=proj(rot(B([sx+4.7*Math.cos(an),sy+4.7*Math.sin(an),z])));q?g.lineTo(p[0],p[1]):g.moveTo(p[0],p[1]);}g.stroke();}}
    const cc=proj([0,1,2].map(i=>(c[0][i]+c[2][i])/2));g.font='600 14px system-ui';g.textAlign='center';g.fillStyle='rgba(0,0,0,.6)';g.fillText(name,cc[0]+1,cc[1]+1);g.fillStyle='#fff';g.fillText(name,cc[0],cc[1]);}
  const top=Object.keys(d.roles).find(f=>d.roles[f]=='dessus'),bot=Object.keys(d.roles).find(f=>d.roles[f]=='dessous');
  document.getElementById('info').innerHTML=`<b>${d.label}</b> &mdash; ${d.scan}. During the scan, face <b>${top}</b> was up and <b>${bot}</b> on the table. Painted from ${d.frames_used} of ${d.frames} frames.`;}
cv.onpointerdown=e=>{drag=[e.clientX,e.clientY];cv.setPointerCapture(e.pointerId)};cv.onpointerup=()=>drag=null;
cv.onpointermove=e=>{if(!drag)return;ry+=(e.clientX-drag[0])*0.01;rx+=(e.clientY-drag[1])*0.01;drag=[e.clientX,e.clientY];draw()};ss.onchange=ls.onchange=draw;draw();
</script></body></html>"""
open(a.out, "w", encoding="utf8").write(PAGE.replace("__DATA__", json.dumps(data)).replace("__LO__", f"{lo:.4f}").replace("__HI__", f"{hi:.4f}"))
print(f"{a.out}: {len(data)} scan(s), colour scale {lo:.3f} -> {hi:.3f}")
