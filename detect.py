import argparse
import csv
import os
import platform
import sys
import time
from pathlib import Path
import threading
import queue

import torch
import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# ====== Setup path YOLOv5 ======
FILE = Path(__file__).resolve()
ROOT = FILE.parent / "yolov5"  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

from ultralytics.utils.plotting import Annotator, colors, save_one_box
from models.common import DetectMultiBackend
from utils.general import (
    LOGGER,
    Profile,
    check_file,
    check_img_size,
    check_imshow,
    check_requirements,
    colorstr,
    increment_path,
    non_max_suppression,
    print_args,
    scale_boxes,
    strip_optimizer,
    xyxy2xywh,
)
from utils.torch_utils import select_device, smart_inference_mode
from utils.augmentations import letterbox

class YOLOv5Detector:
    def __init__(self, 
                 weights=ROOT / "yolov5s.pt",
                 data=ROOT / "data/coco128.yaml",
                 imgsz=(640, 640),
                 conf_thres=0.25,
                 iou_thres=0.45,
                 max_det=1000,
                 device="",
                 classes=None,
                 agnostic_nms=False,
                 augment=False,
                 half=False,
                 dnn=False,
                 save_txt=False,
                 save_format=0,
                 save_csv=False,
                 save_conf=False,
                 save_crop=False,
                 save_img=True,
                 project=ROOT / "runs/detect",
                 name="webcam",
                 exist_ok=False,
                 line_thickness=3,
                 hide_labels=False,
                 hide_conf=False,
                 visualize=False):
        
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.max_det = max_det
        self.classes = classes
        self.agnostic_nms = agnostic_nms
        self.augment = augment
        self.save_txt = save_txt
        self.save_format = save_format
        self.save_csv = save_csv
        self.save_conf = save_conf
        self.save_crop = save_crop
        self.save_img = save_img
        self.line_thickness = line_thickness
        self.hide_labels = hide_labels
        self.hide_conf = hide_conf
        self.visualize = visualize
        
        # Directories
        self.save_dir = increment_path(Path(project) / name, exist_ok=exist_ok)
        (self.save_dir / "labels" if save_txt else self.save_dir).mkdir(parents=True, exist_ok=True)
        
        # Load model
        self.device = select_device(device)
        self.model = DetectMultiBackend(weights, device=self.device, dnn=dnn, data=data, fp16=half)
        self.stride, self.names, self.pt = self.model.stride, self.model.names, self.model.pt
        self.imgsz = check_img_size(imgsz, s=self.stride)
        
        # Warmup
        LOGGER.info("Warming up model...")
        self.model.warmup(imgsz=(1 if self.pt or self.model.triton else 1, 3, *self.imgsz))
        
        # Statistics
        self.seen = 0
        self.dt = (Profile(device=self.device), Profile(device=self.device), Profile(device=self.device))
        
        # CSV setup
        if self.save_csv:
            self.csv_path = self.save_dir / "predictions.csv"
        
        LOGGER.info(f"YOLOv5 Detector initialized. Results will be saved to {colorstr('bold', self.save_dir)}")

    def write_to_csv(self, image_name, prediction, confidence):
        """Writes prediction data for an image to a CSV file, appending if the file exists."""
        data = {"Image Name": image_name, "Prediction": prediction, "Confidence": confidence}
        file_exists = os.path.isfile(self.csv_path)
        with open(self.csv_path, mode="a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=data.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(data)

    def preprocess_frame(self, im0):
        """Preprocess frame exactly like detect.py"""
        # Letterbox
        im = letterbox(im0, self.imgsz, stride=self.stride, auto=self.pt)[0]  # resize
        im = im.transpose((2, 0, 1))[::-1]  # HWC to CHW, BGR to RGB
        im = np.ascontiguousarray(im)  # contiguous
        
        # Convert to tensor
        im = torch.from_numpy(im).to(self.model.device)
        im = im.half() if self.model.fp16 else im.float()  # uint8 to fp16/32
        im /= 255  # 0 - 255 to 0.0 - 1.0
        if len(im.shape) == 3:
            im = im[None]  # expand for batch dim
        
        return im

    @smart_inference_mode()
    def detect_frame(self, im0, frame_count=0):
        """Detect objects in frame using exact pipeline from detect.py"""
        self.seen += 1
        
        # Image name for saving
        image_name = f"frame_{frame_count:06d}.jpg"
        
        with self.dt[0]:
            im = self.preprocess_frame(im0)
            if self.model.xml and im.shape[0] > 1:
                ims = torch.chunk(im, im.shape[0], 0)

        # Inference
        with self.dt[1]:
            visualize = increment_path(self.save_dir / f"frame_{frame_count:06d}", mkdir=True) if self.visualize else False
            if self.model.xml and im.shape[0] > 1:
                pred = None
                for image in ims:
                    if pred is None:
                        pred = self.model(image, augment=self.augment, visualize=visualize).unsqueeze(0)
                    else:
                        pred = torch.cat((pred, self.model(image, augment=self.augment, visualize=visualize).unsqueeze(0)), dim=0)
                pred = [pred, None]
            else:
                pred = self.model(im, augment=self.augment, visualize=visualize)

        # NMS
        with self.dt[2]:
            pred = non_max_suppression(pred, self.conf_thres, self.iou_thres, self.classes, self.agnostic_nms, max_det=self.max_det)

        # Process predictions
        det = pred[0]  # detections for single image
        
        # Copy frame for processing
        im0_copy = im0.copy()
        
        # Setup paths
        save_path = str(self.save_dir / image_name)
        txt_path = str(self.save_dir / "labels" / f"frame_{frame_count:06d}")
        
        # Print string setup
        s = f"frame {frame_count}: {im.shape[2]}x{im.shape[3]} "
        gn = torch.tensor(im0.shape)[[1, 0, 1, 0]]  # normalization gain whwh
        imc = im0.copy() if self.save_crop else im0  # for save_crop
        annotator = Annotator(im0, line_width=self.line_thickness, example=str(self.names))
        
        if len(det):
            # Rescale boxes from img_size to im0 size
            det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0.shape).round()

            # Print results
            for c in det[:, 5].unique():
                n = (det[:, 5] == c).sum()  # detections per class
                s += f"{n} {self.names[int(c)]}{'s' * (n > 1)}, "  # add to string

            # Write results
            for *xyxy, conf, cls in reversed(det):
                c = int(cls)  # integer class
                label = self.names[c] if self.hide_conf else f"{self.names[c]}"
                confidence = float(conf)
                confidence_str = f"{confidence:.2f}"

                if self.save_csv:
                    self.write_to_csv(image_name, label, confidence_str)

                if self.save_txt:  # Write to file
                    if self.save_format == 0:
                        coords = (
                            (xyxy2xywh(torch.tensor(xyxy).view(1, 4)) / gn).view(-1).tolist()
                        )  # normalized xywh
                    else:
                        coords = (torch.tensor(xyxy).view(1, 4) / gn).view(-1).tolist()  # xyxy
                    line = (cls, *coords, conf) if self.save_conf else (cls, *coords)  # label format
                    with open(f"{txt_path}.txt", "a") as f:
                        f.write(("%g " * len(line)).rstrip() % line + "\n")

                # Add bbox to image
                c = int(cls)  # integer class
                label = None if self.hide_labels else (self.names[c] if self.hide_conf else f"{self.names[c]} {conf:.2f}")
                annotator.box_label(xyxy, label, color=colors(c, True))
                
                if self.save_crop:
                    save_one_box(xyxy, imc, file=self.save_dir / "crops" / self.names[c] / f"frame_{frame_count:06d}.jpg", BGR=True)

        # Get annotated result
        im0 = annotator.result()
        
        # Save image
        if self.save_img:
            cv2.imwrite(save_path, im0)

        # Print time (inference-only)
        LOGGER.info(f"{s}{'' if len(det) else '(no detections), '}{self.dt[1].dt * 1e3:.1f}ms")
        
        return im0, len(det)

    def get_speed_info(self):
        """Get speed information like detect.py"""
        if self.seen > 0:
            t = tuple(x.t / self.seen * 1e3 for x in self.dt)  # speeds per image
            return f"Speed: %.1fms pre-process, %.1fms inference, %.1fms NMS per image at shape {(1, 3, *self.imgsz)}" % t
        return "No frames processed yet"

# ====== Global detector instance ======
detector = None
frame_queue = queue.Queue(maxsize=2)

def camera_thread():
    """Camera capture thread"""
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Put frame in queue (non-blocking)
        if not frame_queue.full():
            frame_queue.put((frame, frame_count))
        
        frame_count += 1
        time.sleep(0.01)  # Small delay to prevent CPU overload
    
    cap.release()

def gen_frames():
    """Generate frames for streaming"""
    global detector
    
    if detector is None:
        # Initialize detector with default parameters
        detector = YOLOv5Detector(
            weights=ROOT / "runs/train/exp/weights/best.pt",  # Change to your model path
            conf_thres=0.25,
            iou_thres=0.45,
            max_det=1000,
            save_img=True,
            save_txt=False,
            save_csv=True,
            line_thickness=3
        )
    
    # Start camera thread
    camera_thread_obj = threading.Thread(target=camera_thread, daemon=True)
    camera_thread_obj.start()
    
    while True:
        try:
            # Get frame from queue
            if not frame_queue.empty():
                frame, frame_count = frame_queue.get()
                
                # Detect objects
                annotated_frame, detection_count = detector.detect_frame(frame, frame_count)
                
                # Encode frame
                ret, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ret:
                    frame_bytes = buffer.tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            else:
                time.sleep(0.01)  # Small delay when no frames available
                
        except Exception as e:
            LOGGER.error(f"Error in gen_frames: {e}")
            break

# ====== FastAPI Setup ======
app = FastAPI(title="YOLOv5 Real-time Detection", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def index():
    return {
        "message": "YOLOv5 Real-time Detection API",
        "endpoints": {
            "/": "This info",
            "/video": "Video stream",
            "/stats": "Detection statistics",
            "/config": "Current configuration"
        }
    }

@app.get("/video")
def video_feed():
    """Video streaming endpoint"""
    return StreamingResponse(gen_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/stats")
def get_stats():
    """Get detection statistics"""
    global detector
    if detector:
        return {
            "frames_processed": detector.seen,
            "speed_info": detector.get_speed_info(),
            "model_info": {
                "stride": int(detector.stride),
                "names": detector.names,
                "img_size": detector.imgsz
            }
        }
    return {"message": "Detector not initialized"}

@app.get("/config")
def get_config():
    """Get current configuration"""
    global detector
    if detector:
        return {
            "conf_thres": detector.conf_thres,
            "iou_thres": detector.iou_thres,
            "max_det": detector.max_det,
            "classes": detector.classes,
            "agnostic_nms": detector.agnostic_nms,
            "save_txt": detector.save_txt,
            "save_csv": detector.save_csv,
            "save_img": detector.save_img,
            "line_thickness": detector.line_thickness
        }
    return {"message": "Detector not initialized"}

def parse_opt():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", nargs="+", type=str, default=ROOT / "yolov5s.pt", help="model path")
    parser.add_argument("--data", type=str, default=ROOT / "data/coco128.yaml", help="dataset.yaml path")
    parser.add_argument("--imgsz", "--img", "--img-size", nargs="+", type=int, default=[640], help="inference size h,w")
    parser.add_argument("--conf-thres", type=float, default=0.25, help="confidence threshold")
    parser.add_argument("--iou-thres", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--max-det", type=int, default=1000, help="maximum detections per image")
    parser.add_argument("--device", default="", help="cuda device, i.e. 0 or 0,1,2,3 or cpu")
    parser.add_argument("--save-txt", action="store_true", help="save results to *.txt")
    parser.add_argument("--save-csv", action="store_true", help="save results in CSV format")
    parser.add_argument("--save-conf", action="store_true", help="save confidences in --save-txt labels")
    parser.add_argument("--save-crop", action="store_true", help="save cropped prediction boxes")
    parser.add_argument("--classes", nargs="+", type=int, help="filter by class: --classes 0, or --classes 0 2 3")
    parser.add_argument("--agnostic-nms", action="store_true", help="class-agnostic NMS")
    parser.add_argument("--augment", action="store_true", help="augmented inference")
    parser.add_argument("--half", action="store_true", help="use FP16 half-precision inference")
    parser.add_argument("--dnn", action="store_true", help="use OpenCV DNN for ONNX inference")
    parser.add_argument("--project", default=ROOT / "runs/detect", help="save results to project/name")
    parser.add_argument("--name", default="webcam", help="save results to project/name")
    parser.add_argument("--exist-ok", action="store_true", help="existing project/name ok, do not increment")
    parser.add_argument("--line-thickness", default=3, type=int, help="bounding box thickness (pixels)")
    parser.add_argument("--hide-labels", default=False, action="store_true", help="hide labels")
    parser.add_argument("--hide-conf", default=False, action="store_true", help="hide confidences")
    parser.add_argument("--host", default="0.0.0.0", help="server host")
    parser.add_argument("--port", default=8001, type=int, help="server port")
    
    opt = parser.parse_args()
    opt.imgsz *= 2 if len(opt.imgsz) == 1 else 1  # expand
    print_args(vars(opt))
    return opt

def main():
    """Main function"""
    global detector
    
    # Parse arguments
    opt = parse_opt()
    
    # Check requirements
    check_requirements(ROOT / "requirements.txt", exclude=("tensorboard", "thop"))
    
    # Initialize detector
    detector = YOLOv5Detector(
        weights=opt.weights[0] if isinstance(opt.weights, list) else opt.weights,
        data=opt.data,
        imgsz=opt.imgsz,
        conf_thres=opt.conf_thres,
        iou_thres=opt.iou_thres,
        max_det=opt.max_det,
        device=opt.device,
        classes=opt.classes,
        agnostic_nms=opt.agnostic_nms,
        augment=opt.augment,
        half=opt.half,
        dnn=opt.dnn,
        save_txt=opt.save_txt,
        save_csv=opt.save_csv,
        save_conf=opt.save_conf,
        save_crop=opt.save_crop,
        project=opt.project,
        name=opt.name,
        exist_ok=opt.exist_ok,
        line_thickness=opt.line_thickness,
        hide_labels=opt.hide_labels,
        hide_conf=opt.hide_conf
    )
    
    # Start server
    LOGGER.info(f"Starting server on http://{opt.host}:{opt.port}")
    LOGGER.info(f"Video stream available at: http://{opt.host}:{opt.port}/video")
    
    uvicorn.run(app, host=opt.host, port=opt.port, log_level="info")

if __name__ == "__main__":
    main()