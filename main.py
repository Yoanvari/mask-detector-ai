import sys
import cv2
import torch
import numpy as np
import requests
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path

FILE = Path(__file__).resolve()
ROOT = FILE.parent / "yolov5"
sys.path.append(str(ROOT))

from utils.general import non_max_suppression, scale_boxes, check_img_size
from utils.augmentations import letterbox
from utils.torch_utils import select_device
from utils.plots import Annotator, colors
from models.common import DetectMultiBackend

# ====== ESP32 Config ======
ESP32_CAPTURE_URL = "http://192.168.0.102/capture"
ESP32_RELAY_URL = "http://192.168.0.102/relay?state=on"

# ====== YOLOv5 Setup ======
FILE = Path(__file__).resolve()
ROOT = FILE.parent / "yolov5"
sys.path.append(str(ROOT))

weights_path = ROOT / "runs/train/exp/weights/best.pt"
device = select_device("")  # auto cuda/cpu
model = DetectMultiBackend(weights=str(weights_path), device=device, dnn=False, data=ROOT / "data/coco128.yaml", fp16=False)
stride, names, pt = model.stride, model.names, model.pt
imgsz = check_img_size((640, 640), s=stride)

# ====== FastAPI Setup ======
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ====== Helper Functions ======
def get_esp32_frame():
    """Fetch image from ESP32"""
    try:
        response = requests.get(ESP32_CAPTURE_URL, timeout=1)
        if response.status_code == 200:
            img_array = np.frombuffer(response.content, np.uint8)
            frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            return frame
    except Exception as e:
        print(f"Error fetching ESP32 frame: {e}")
    return None

def trigger_relay():
    """Trigger solenoid via ESP32"""
    try:
        requests.get(ESP32_RELAY_URL, timeout=1)
        print("Relay triggered!")
    except Exception as e:
        print(f"Failed to trigger relay: {e}")

def preprocess_frame(frame, imgsz, stride):
    """Resize, pad, convert frame for YOLOv5"""
    img = letterbox(frame, imgsz, stride=stride)[0]
    img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR -> RGB, HWC -> CHW
    img = np.ascontiguousarray(img)
    img = torch.from_numpy(img).to(device)
    img = img.float() / 255.0
    if img.ndimension() == 3:
        img = img.unsqueeze(0)
    return img

def detect_mask():
    """Detect mask from ESP32 frame and return log info"""
    frame = get_esp32_frame()
    if frame is None:
        return {"status": "failed", "message": "No frame received from ESP32"}

    im = preprocess_frame(frame, imgsz, stride)
    pred = model(im, augment=False, visualize=False)
    pred = non_max_suppression(pred, 0.25, 0.45, None, False, max_det=1000)

    mask_detected = False
    detections = []

    for det in pred:
        if len(det):
            det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], frame.shape).round()
            for *xyxy, conf, cls in reversed(det):
                c = int(cls)
                label = names[c]
                confidence = float(conf)
                detections.append({"label": label, "confidence": round(confidence, 2)})
                if label.lower() in ["mask", "masked"]:
                    mask_detected = True

    if mask_detected:
        trigger_relay()

    return {
        "status": "ok",
        "mask_detected": mask_detected,
        "detections": detections
    }

# ====== FastAPI Endpoints ======
@app.get("/")
def index():
    return {"message": "YOLOv5 Mask Detection ESP32"}

@app.get("/log")
def log():
    """Return latest mask detection log"""
    return detect_mask()

# ====== Main ======
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)

