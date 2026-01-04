import argparse
import csv
import os
import platform
import sys
import time
from pathlib import Path
import threading
import queue
import requests
from io import BytesIO
from PIL import Image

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

class ESP32Interface:
    def __init__(self, esp32_ip="192.168.0.102", capture_interval=1.0, timeout=5):
        self.esp32_ip = esp32_ip
        self.capture_url = f"http://{esp32_ip}/capture"
        self.relay_on_url = f"http://{esp32_ip}/relay?state=on"
        self.relay_off_url = f"http://{esp32_ip}/relay?state=off"
        self.capture_interval = capture_interval
        self.timeout = timeout
        self.last_relay_time = 0
        self.relay_cooldown = 3.0  # Minimum 3 seconds between relay activations
        
        LOGGER.info(f"ESP32 Interface initialized - IP: {esp32_ip}")
        LOGGER.info(f"Capture URL: {self.capture_url}")
        LOGGER.info(f"Relay Control: {self.relay_on_url}")
    
    def capture_image(self):
        """Capture image from ESP32 camera"""
        try:
            response = requests.get(self.capture_url, timeout=self.timeout)
            if response.status_code == 200:
                # Convert bytes to OpenCV image
                image = Image.open(BytesIO(response.content))
                # Convert PIL to OpenCV format (RGB to BGR)
                opencv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
                return opencv_image
            else:
                LOGGER.warning(f"Failed to capture image. Status code: {response.status_code}")
                return None
        except requests.exceptions.Timeout:
            LOGGER.warning("ESP32 capture timeout")
            return None
        except requests.exceptions.ConnectionError:
            LOGGER.warning("ESP32 connection error")
            return None
        except Exception as e:
            LOGGER.error(f"ESP32 capture error: {e}")
            return None
    
    def control_relay(self, state="on"):
        """Control ESP32 relay/solenoid"""
        current_time = time.time()
        if current_time - self.last_relay_time < self.relay_cooldown:
            LOGGER.info(f"Relay cooldown active. Skipping activation.")
            return False
            
        try:
            url = self.relay_on_url if state == "on" else self.relay_off_url
            response = requests.get(url, timeout=self.timeout)
            if response.status_code == 200:
                self.last_relay_time = current_time
                LOGGER.info(f"Relay {state} command sent successfully")
                return True
            else:
                LOGGER.warning(f"Failed to control relay. Status code: {response.status_code}")
                return False
        except Exception as e:
            LOGGER.error(f"ESP32 relay control error: {e}")
            return False\
            
class YOLOv5Detector:
    def __init__(self, 
                 weights=ROOT / "yolov5/runs/train/exp/weights/best.pt",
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
                 visualize=False,
                 mask_class_name="mask"):
        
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
        self.mask_class_name = mask_class_name
        
        # Initialize detection statistics
        self.total_detections = 0
        self.masked_detections = 0
        self.relay_activations = 0
        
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
    def detect_frame(self, im0, frame_count=0, esp32_interface=None):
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
        
        # Mask detection flag
        mask_detected = False
        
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
                
                self.total_detections += 1

                # Check for mask detection (adjust class name as needed)
                if self.names[c].lower() in ['mask', 'masked', 'with_mask', 'person_with_mask', self.mask_class_name.lower()]:
                    mask_detected = True
                    self.masked_detections += 1
                    LOGGER.info(f"🎭 MASK DETECTED! Class: {self.names[c]}, Confidence: {confidence_str}")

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

                # Add bbox to image - highlight mask detection
                c = int(cls)  # integer class
                if self.names[c].lower() in ['mask', 'masked', 'with_mask', 'person_with_mask', self.mask_class_name.lower()]:
                    # Special highlighting for mask detection
                    label = None if self.hide_labels else f"✅ {self.names[c]} {conf:.2f}" if not self.hide_conf else f"✅ {self.names[c]}"
                    annotator.box_label(xyxy, label, color=(0, 255, 0))  # Green for mask
                else:
                    label = None if self.hide_labels else (self.names[c] if self.hide_conf else f"{self.names[c]} {conf:.2f}")
                    annotator.box_label(xyxy, label, color=colors(c, True))
                
                if self.save_crop:
                    save_one_box(xyxy, imc, file=self.save_dir / "crops" / self.names[c] / f"frame_{frame_count:06d}.jpg", BGR=True)

        # Control ESP32 relay if mask detected
        if mask_detected and esp32_interface:
            if esp32_interface.control_relay("on"):
                self.relay_activations += 1
                # Add visual indicator on image
                cv2.putText(im0, "RELAY ACTIVATED!", (50, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Get annotated result
        im0 = annotator.result()
        
        # Add detection statistics to image
        cv2.putText(im0, f"Total: {self.total_detections} | Masks: {self.masked_detections} | Relays: {self.relay_activations}", 
                   (10, im0.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Save image
        if self.save_img:
            cv2.imwrite(save_path, im0)

        # Print time (inference-only)
        LOGGER.info(f"{s}{'' if len(det) else '(no detections), '}{self.dt[1].dt * 1e3:.1f}ms")
        
        return im0, len(det), mask_detected

    def get_detection_stats(self):
        """Get detection statistics"""
        return {
            "total_detections": self.total_detections,
            "masked_detections": self.masked_detections,
            "relay_activations": self.relay_activations,
            "mask_detection_rate": f"{(self.masked_detections/max(1, self.total_detections))*100:.1f}%"
        }
    
    def get_speed_info(self):
        """Get speed information like detect.py"""
        if self.seen > 0:
            t = tuple(x.t / self.seen * 1e3 for x in self.dt)  # speeds per image
            return f"Speed: %.1fms pre-process, %.1fms inference, %.1fms NMS per image at shape {(1, 3, *self.imgsz)}" % t
        return "No frames processed yet"

# ====== Global instances ======
detector = None
esp32_interface = None
frame_queue = queue.Queue(maxsize=2)

def esp32_capture_thread():
    """ESP32 image capture thread - captures every 1 second"""
    global esp32_interface
    
    if not esp32_interface:
        LOGGER.error("ESP32 interface not initialized")
        return
    
    frame_count = 0
    
    while True:
        try:
            # Capture image from ESP32
            frame = esp32_interface.capture_image()
            
            if frame is not None:
                # Put frame in queue (non-blocking)
                if not frame_queue.full():
                    frame_queue.put((frame, frame_count))
                    LOGGER.info(f"📸 ESP32 image captured - Frame {frame_count}")
                else:
                    LOGGER.warning("Frame queue full, dropping frame")
                
                frame_count += 1
            else:
                LOGGER.warning("Failed to capture ESP32 image")
            
            # Wait for next capture (1 second interval)
            time.sleep(esp32_interface.capture_interval)
            
        except Exception as e:
            LOGGER.error(f"ESP32 capture thread error: {e}")
            time.sleep(1)  # Wait before retrying

def gen_frames():
    """Generate frames for streaming from ESP32"""
    global detector, esp32_interface
    
    if detector is None:
        # Initialize detector with default parameters
        detector = YOLOv5Detector(
            weights=ROOT / "yolov5/runs/train/exp/weights/best.pt",  # Change to your model path
            conf_thres=0.25,
            iou_thres=0.45,
            max_det=1000,
            save_img=True,
            save_txt=False,
            save_csv=True,
            line_thickness=3,
            mask_class_name="mask"  # Adjust based on your model's class name
        )
    
    if esp32_interface is None:
        esp32_interface = ESP32Interface()
    
    # Start ESP32 capture thread
    esp32_thread = threading.Thread(target=esp32_capture_thread, daemon=True)
    esp32_thread.start()
    LOGGER.info("🚀 ESP32 capture thread started")
    
    last_frame = None
    no_frame_count = 0
    
    while True:
        try:
            # Get frame from queue
            if not frame_queue.empty():
                frame, frame_count = frame_queue.get()
                last_frame = frame
                no_frame_count = 0
                
                # Detect objects
                annotated_frame, detection_count, mask_detected = detector.detect_frame(
                    frame, frame_count, esp32_interface
                )
                
                # Add ESP32 status info
                status_text = f"ESP32: {esp32_interface.esp32_ip} | Interval: {esp32_interface.capture_interval}s"
                cv2.putText(annotated_frame, status_text, (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                
                if mask_detected:
                    cv2.putText(annotated_frame, "🎭 MASK DETECTED - RELAY ON", (10, 70), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                
                # Encode frame
                ret, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ret:
                    frame_bytes = buffer.tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                    
            else:
                no_frame_count += 1
                
                # If no new frames for too long, show last frame or placeholder
                if last_frame is not None and no_frame_count < 100:
                    # Show last frame with "waiting" indicator
                    waiting_frame = last_frame.copy()
                    cv2.putText(waiting_frame, f"Waiting for next ESP32 capture... ({no_frame_count})", 
                               (10, waiting_frame.shape[0] - 40), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    
                    ret, buffer = cv2.imencode('.jpg', waiting_frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
                    if ret:
                        frame_bytes = buffer.tobytes()
                        yield (b'--frame\r\n'
                               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                
                time.sleep(0.1)  # Check for new frames every 100ms
                
        except Exception as e:
            LOGGER.error(f"Error in gen_frames: {e}")
            time.sleep(0.5)
            continue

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
        "message": "YOLOv5 ESP32 Mask Detection & Relay Control",
        "esp32_info": {
            "ip": esp32_interface.esp32_ip if esp32_interface else "Not initialized",
            "capture_url": esp32_interface.capture_url if esp32_interface else "N/A",
            "relay_control": esp32_interface.relay_on_url if esp32_interface else "N/A",
            "capture_interval": f"{esp32_interface.capture_interval}s" if esp32_interface else "N/A"
        },
        "endpoints": {
            "/": "This info",
            "/video": "Video stream from ESP32",
            "/stats": "Detection statistics",
            "/config": "Current configuration",
            "/esp32/test": "Test ESP32 connection",
            "/relay/test": "Test relay control"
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