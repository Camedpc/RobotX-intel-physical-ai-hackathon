from ultralytics import YOLO
m=YOLO("weights/hand_yolov8n.pt")
m.train(data="data2/data.yaml",epochs=20,imgsz=640,batch=16,device="mps",workers=0,optimizer="AdamW",lr0=0.001,
        patience=0,plots=False,project="runs",name="ft2",exist_ok=True,amp=False,
        mosaic=0.5,degrees=5,scale=0.4,hsv_h=0.015,fliplr=0.5,close_mosaic=3,verbose=False)
