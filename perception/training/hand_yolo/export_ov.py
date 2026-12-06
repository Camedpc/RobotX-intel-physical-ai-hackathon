"""best.pt -> OpenVINO IR (FP16, static 1x3x640x640, output (1, 5, 8400): cx, cy, w, h, score). usage: export_ov.py best.pt out.xml"""
import sys, torch, openvino as ov
from ultralytics import YOLO
net=YOLO(sys.argv[1]).model.float().eval().fuse(); net.model[-1].export=True   # head returns the plain tensor
for p in net.parameters(): p.requires_grad=False
x=torch.zeros(1,3,640,640)
with torch.no_grad(): net(x)   # warm-up: builds the head's anchor grids before tracing (export fails without it)
ov.save_model(ov.convert_model(net,example_input=x),sys.argv[2],compress_to_fp16=True)
print("saved",sys.argv[2])
