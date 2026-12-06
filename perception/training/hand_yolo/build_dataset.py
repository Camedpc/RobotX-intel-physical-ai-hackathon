"""v2 labels. A hand box = (YOLO box score >= 0.55 that is NOT the idle robot gripper) OR (a changed skin-coloured blob).
'Idle gripper' = a YOLO box in the robot area with no skin blob inside/overlapping it. Position alone never decides."""
import sys, glob, os, shutil, cv2, numpy as np
sys.path.insert(0,"../RobotX-intel-physical-ai-hackathon/perception/src")
from perception.safety import HandGuard
from ultralytics import YOLO
REC="/Users/pavelmatveev/university/Physical_AI/RobotX-intel-physical-ai-hackathon-dev_(old_repo)/perception/recordings/rec_20261205_043242"
EPS="../videos_per_episode_with_good_defect"; OUT="data2"
shutil.rmtree(OUT,ignore_errors=True)
for s in ("train","val","heldout_hands","heldout_robot"):
    os.makedirs(f"{OUT}/{s}/images"); os.makedirs(f"{OUT}/{s}/labels")
m=YOLO("runs/detect/runs/ft1/weights/best.pt")
cal=cv2.imread(REC+"_calib_color.png"); g=HandGuard(); g.calibrate([cal]*3)
def skin_blobs(f, min_px=28):
    """boxes (x0,y0,x1,y1) in original pixels of changed skin-coloured blobs"""
    ycc=g._ycrcb(f); h,w=ycc.shape[:2]
    sk=cv2.inRange(ycc,g._lo,g._hi); d=cv2.absdiff(ycc,g._ref)
    dm=cv2.max(cv2.extractChannel(d,1),cv2.extractChannel(d,2)); cv2.bitwise_and(sk,cv2.compare(dm,g._tol,cv2.CMP_GT),dst=sk)
    mask=cv2.morphologyEx(sk,cv2.MORPH_OPEN,g._kernel)
    hsv=cv2.cvtColor(f,cv2.COLOR_BGR2HSV)
    n,_,st,_=cv2.connectedComponentsWithStats(mask,connectivity=8); sx,sy=f.shape[1]/w,f.shape[0]/h; out=[]
    for i in range(1,n):
        x,y,bw,bh,a=st[i]
        if bw*sx>=min_px and bh*sy>=min_px and a/(w*h)>=0.0025:
            box=(x*sx,y*sy,(x+bw)*sx,(y+bh)*sy); crop=hsv[int(box[1]):int(box[3]),int(box[0]):int(box[2])]
            hh,ss=crop[...,0],crop[...,1]
            if (((hh>=4)&(hh<=22))&(ss>165)).mean()>0.25: continue     # orange bowl paint, not skin
            out.append(box)
    return out
def inter(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def area(a): return (a[2]-a[0])*(a[3]-a[1])
def save(split,name,img,boxes):
    cv2.imwrite(f"{OUT}/{split}/images/{name}.jpg",img,[cv2.IMWRITE_JPEG_QUALITY,92]); h,w=img.shape[:2]
    with open(f"{OUT}/{split}/labels/{name}.txt","w") as f:
        for b in boxes: f.write(f"0 {(b[0]+b[2])/2/w:.6f} {(b[1]+b[3])/2/h:.6f} {(b[2]-b[0])/w:.6f} {(b[3]-b[1])/h:.6f}\n")
cap=cv2.VideoCapture(REC+"_raw.mp4"); n=int(cap.get(7)); st=dict(pos=0,skip=0,from_blob=0,gripper_neg=0); kept=[]
for k in range(70,n,6):
    held = k>=0.6*n
    if held and (k-70)%12: continue          # held-out hands: same stride-12 frames as before
    cap.set(1,k); ok,f=cap.read()
    if not ok: continue
    r=m.predict(f,imgsz=640,conf=0.25,verbose=False)[0]
    yb=list(zip(r.boxes.xyxy.tolist(),r.boxes.conf.tolist())); blobs=skin_blobs(f)
    labels=[]; ambiguous=False
    for b,c in yb:
        confirmed=any(inter(b,s)>0.15*min(area(b),area(s)) for s in blobs)
        if c>=0.55 and (confirmed or not (520<=(b[0]+b[2])/2<=760 and 60<=(b[1]+b[3])/2<=260)): labels.append(b)
        elif c>=0.55: st["gripper_neg"]+=1          # strong box in the robot area with no skin: the idle gripper -> background
        elif confirmed: pass                         # weak box on a skin blob: the blob rule below labels it
        else: ambiguous=True                         # weak box, no skin evidence: unknown -> leave this frame out
    for s in blobs:
        if not any(inter(s,l)>0.3*area(s) for l in labels):
            pad=0.06*max(s[2]-s[0],s[3]-s[1]); labels.append((max(0,s[0]-pad),max(0,s[1]-pad),min(f.shape[1],s[2]+pad),min(f.shape[0],s[3]+pad))); st["from_blob"]+=1
    if ambiguous or not labels: st["skip"]+=1; continue
    save("heldout_hands" if held else "train",f"rec_{k:05d}",f,labels); st["pos"]+=1; kept.append(k)
print("recording:",st)
for p in sorted(glob.glob(f"{EPS}/*/*_overhead.mp4")):
    ep=os.path.basename(p).split("_")[1]; cap=cv2.VideoCapture(p); nn=int(cap.get(7))
    split="heldout_robot" if int(ep)>=24 else "train"
    for k in range(0,nn,8):
        cap.set(1,k); ok,f=cap.read()
        if ok: save(split,f"ep{ep}_{k:04d}",f,[])
tr=sorted(glob.glob(f"{OUT}/train/images/*.jpg"))
for i,p in enumerate(tr):
    if i%5==0:
        b=os.path.basename(p)[:-4]; shutil.move(p,f"{OUT}/val/images/{b}.jpg"); shutil.move(f"{OUT}/train/labels/{b}.txt",f"{OUT}/val/labels/{b}.txt")
for s in ("train","val","heldout_hands","heldout_robot"):
    ims=glob.glob(f"{OUT}/{s}/images/*.jpg"); pos=sum(os.path.getsize(x.replace('images','labels')[:-4]+'.txt')>0 for x in ims); print(s,len(ims),"images,",pos,"with hands")
open(f"{OUT}/data.yaml","w").write(f"path: {os.path.abspath(OUT)}\ntrain: train/images\nval: val/images\nnames:\n  0: hand\n")
# contact sheet of labels for a visual check (frames near the robot base first)
near=[k for k in kept if 100<=k<=400][::3][:6]; rest=[k for k in kept if k>400][::max(1,len(kept)//18)][:18]; tiles=[]
for k in near+rest:
    sp="heldout_hands" if k>=0.6*n else "train"; sp2=sp if os.path.exists(f"{OUT}/{sp}/images/rec_{k:05d}.jpg") else "val"
    p=f"{OUT}/{sp2}/images/rec_{k:05d}.jpg"
    if not os.path.exists(p): continue
    im=cv2.imread(p); H,W=im.shape[:2]
    for line in open(p.replace("images","labels")[:-4]+".txt"):
        _,cx,cy,bw,bh=map(float,line.split()); cv2.rectangle(im,(int((cx-bw/2)*W),int((cy-bh/2)*H)),(int((cx+bw/2)*W),int((cy+bh/2)*H)),(0,0,255),5)
    tiles.append(cv2.putText(cv2.resize(im,(320,180)),str(k),(5,18),0,0.55,(0,255,255),2))
while len(tiles)%6: tiles.append(np.zeros((180,320,3),np.uint8))
cv2.imwrite(sys.argv[1]+"/labels_v2.jpg",np.vstack([np.hstack(tiles[i:i+6]) for i in range(0,len(tiles),6)]))
