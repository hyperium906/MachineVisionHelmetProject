from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.train(
    data="Hard-Hat-Workers-2/data.yaml",
    epochs=50,
    imgsz=640,
    batch=8,
    name="helmet_yolo_v12_local"
)
