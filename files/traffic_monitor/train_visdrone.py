"""train_visdrone.py - make YOLO much better at DRONE / TOP-VIEW photos (fine-tuning).

Run this on Google Colab (free GPU):  Runtime > Change runtime type > T4 GPU
    !pip install ultralytics
    !python train_visdrone.py

VisDrone is a drone-photo dataset that Ultralytics downloads for you (about 2 GB).
When it finishes, your new model is at:  runs/detect/train/weights/best.pt
Download best.pt, then in the app sidebar paste its path into "Custom trained model".
"""
from ultralytics import YOLO

model = YOLO("yolov8m.pt")                 # start from a normal pre-trained model
model.train(data="VisDrone.yaml",          # drone photos: cars, vans, trucks, buses, motors...
            epochs=50, imgsz=960, batch=16)

metrics = model.val()
print("mAP50 (box accuracy):", round(metrics.box.map50, 3))
