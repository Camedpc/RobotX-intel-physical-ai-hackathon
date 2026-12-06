"""ft1 vs ft2 on (a) held-out robot-only frames, (b) held-out 40% of the recording, (c) whole recording through the real
OpenVINO guard path (gaps after first detection). Usage: eval2.py <ft1.pt> <ft2.pt>"""
import glob, sys, cv2, numpy as np
from ultralytics import YOLO
REC="/Users/pavelmatveev/university/Physical_AI/RobotX-intel-physical-ai-hackathon-dev_(old_repo)/perception/recordings/rec_20261205_043242_raw.mp4"
cap=cv2.VideoCapture(REC); n=int(cap.get(7)); fr={}
for k in range(0,n,4): 
    cap.set(1,k); ok,f=cap.read()
    if ok: fr[k]=f
robot=[cv2.imread(p) for p in sorted(glob.glob("data2/heldout_robot/images/*.jpg"))]
T=(0.25,0.4,0.5)
for name,path in (("ft1",sys.argv[1]),("ft2",sys.argv[2])):
    m=YOLO(path); best={k:0.0 for k in fr}
    for k,f in fr.items():
        r=m.predict(f,imgsz=640,conf=0.1,verbose=False)[0]; best[k]=max(r.boxes.conf.tolist(),default=0.0)
    fp={t:0 for t in T}
    for f in robot:
        c=max(m.predict(f,imgsz=640,conf=0.1,verbose=False)[0].boxes.conf.tolist(),default=0.0)
        for t in T: fp[t]+=c>=t
    print(f"== {name}")
    for t in T:
        allk=[k for k in fr if k>=70]; held=[k for k in allk if k>=0.6*n]; early=[k for k in allk if k<0.6*n]
        hit=lambda ks:100*np.mean([best[k]>=t for k in ks])
        # longest run (in seconds) with no hand in the whole recording after the first one
        flags=[best[k]>=t for k in allk]; run=mx=0
        for h in flags:
            run=0 if h else run+1; mx=max(mx,run)
        print(f"  conf>={t}: frames-with-hand held-out 40% {hit(held):5.1f}% | first 60% (seen in training) {hit(early):5.1f}% | longest gap {mx*4/30:4.1f}s | robot-only FALSE {fp[t]}/{len(robot)}")
