from ultralytics import YOLO

model = YOLO("/runs/detect/helmet_yolo_v12_local4/weights/best.pt")

model.predict(
    source="/Users/joshuadupati/PycharmProjects/MachineVision/Hard-Hat-Workers-2/test/images",
    show=True,
    conf=0.5
)
