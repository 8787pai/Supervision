import os
import cv2
import numpy as np
import torch
import supervision as sv
from ultralytics import YOLO

# =====================================================
# PATHS
# =====================================================
SOURCE_VIDEO_PATH = "/nmhs2/mithun/navaneeth/SEED/vv_road/vv_statue.mp4"
TARGET_VIDEO_PATH = "/nmhs2/mithun/navaneeth/SEED/vv_road/vv_statue_horizontal_only.mp4"

FINE_TUNED_MODEL = "/nmhs2/mithun/navaneeth/SEED/vv_road/runs/detect/train/weights/best.pt"
PRETRAINED_MODEL = "yolo11n.pt"

# Horizontal line position (640x360 space)
LINE_Y = 220

# =====================================================
# DEVICE
# =====================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# =====================================================
# LOAD MODEL (SAFE, NO CRASH)
# =====================================================
if os.path.isfile(FINE_TUNED_MODEL):
    model = YOLO(FINE_TUNED_MODEL)
    CLASS_NAMES = ["car", "motorcycle", "bus", "truck"]
    VEHICLE_CLASS_IDS = [0, 1, 2, 3]
    print("✅ Fine-tuned model loaded")
else:
    model = YOLO(PRETRAINED_MODEL)
    CLASS_NAMES = model.model.names
    VEHICLE_CLASS_IDS = [2, 3, 5, 7]  # car, motorcycle, bus, truck
    print("⚠️ Fine-tuned model NOT found → using pretrained YOLO")

model.to(device)

# =====================================================
# ANNOTATORS (NO LINEZONE ANNOTATOR)
# =====================================================
box_annotator = sv.BoxAnnotator(thickness=3)
label_annotator = sv.LabelAnnotator()

# =====================================================
# VIDEO IO
# =====================================================
cap = cv2.VideoCapture(SOURCE_VIDEO_PATH)

fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(
    TARGET_VIDEO_PATH,
    fourcc,
    fps // 2,
    (width, height)
)

# =====================================================
# TRACKER + LINE ZONE (COUNTING ONLY)
# =====================================================
tracker = sv.ByteTrack()

horizontal_line = sv.LineZone(
    start=sv.Point(0, LINE_Y),
    end=sv.Point(640, LINE_Y)
)

# =====================================================
# PROCESS VIDEO
# =====================================================
print("🚀 Vehicle counting started...")
frame_id = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1
    print(f"Processing frame {frame_id}", end="\r")

    frame_small = cv2.resize(frame, (640, 360))

    results = model(
        frame_small,
        imgsz=640,
        conf=0.25,
        device=device,
        verbose=False
    )[0]

    detections = sv.Detections.from_ultralytics(results)

    if detections.class_id is not None:
        mask = np.isin(detections.class_id, VEHICLE_CLASS_IDS)
        detections = detections[mask]

    if len(detections) > 0:
        detections = tracker.update_with_detections(detections)

        # COUNT ONLY (NO DRAW)
        horizontal_line.trigger(detections)

        labels = [
            f"{CLASS_NAMES[int(detections.class_id[i])]} #{int(detections.tracker_id[i])}"
            for i in range(len(detections))
        ]

        annotated = box_annotator.annotate(frame_small, detections)
        annotated = label_annotator.annotate(annotated, detections, labels)
    else:
        annotated = frame_small

    # DRAW ONE HORIZONTAL LINE ONLY
    cv2.line(
        annotated,
        (0, LINE_Y),
        (640, LINE_Y),
        (0, 255, 255),
        3
    )

    total_count = horizontal_line.in_count + horizontal_line.out_count
    cv2.putText(
        annotated,
        f"Total Vehicles: {total_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 255, 0),
        3
    )

    annotated = cv2.resize(annotated, (width, height))
    out.write(annotated)

cap.release()
out.release()

# =====================================================
# FINAL RESULT
# =====================================================
print("\n✅ ANALYSIS COMPLETE")
print("===================================")
print(f"Vehicles crossed horizontal line: {total_count}")
print(f"IN  : {horizontal_line.in_count}")
print(f"OUT : {horizontal_line.out_count}")
print(f"Output video: {TARGET_VIDEO_PATH}")
print(f"Device: {device}")
print("===================================")
