from ultralytics import YOLO

model = YOLO("runs/detect/helmet_yolo_v12_local4/weights/best.pt")
print(model.names)
