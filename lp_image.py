from PIL import Image
import cv2
import torch
import math 
import function.utils_rotate as utils_rotate
from IPython.display import display
import os
import time
import argparse
import function.helper as helper
import sys

# Allowlist YOLOv5 Model class for torch>=2.6 safe unpickler
try:
    sys.path.append(os.path.join(os.path.dirname(__file__), 'yolov5'))
    from models.yolo import Model as Yolov5Model  # type: ignore
    torch.serialization.add_safe_globals([Yolov5Model])
except Exception:
    pass

# Force torch.load to default to weights_only=False for compatibility with older checkpoints
_orig_torch_load = torch.load
def _torch_load_compat(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _orig_torch_load(*args, **kwargs)
torch.load = _torch_load_compat  # type: ignore

ap = argparse.ArgumentParser()
ap.add_argument('-i', '--image', required=True, help='path to input image or video')
ap.add_argument('--imgsz', type=int, default=512, help='inference size (short side), e.g., 320/416/512/640')
ap.add_argument('--stride', type=int, default=1, help='process every N-th frame for video (>=1)')
ap.add_argument('--fast', action='store_true', help='use nano models if available for faster inference')
args = ap.parse_args()

# Choose weights (fast mode prefers nano models if present)
det_path = 'model/LP_detector.pt'
ocr_path = 'model/LP_ocr.pt'
if args.fast:
    det_fast = 'model/LP_detector_nano_61.pt'
    ocr_fast = 'model/LP_ocr_nano_62.pt'
    if os.path.exists(det_fast):
        det_path = det_fast
    if os.path.exists(ocr_fast):
        ocr_path = ocr_fast

yolo_LP_detect = torch.hub.load('yolov5', 'custom', path=det_path, force_reload=True, source='local')
yolo_license_plate = torch.hub.load('yolov5', 'custom', path=ocr_path, force_reload=True, source='local')
yolo_license_plate.conf = 0.60

def process_frame(frame):
    plates = yolo_LP_detect(frame, size=args.imgsz)
    list_plates = plates.pandas().xyxy[0].values.tolist()
    list_read_plates = set()
    if len(list_plates) == 0:
        lp = helper.read_plate(yolo_license_plate,frame)
        if lp != "unknown":
            cv2.putText(frame, lp, (7, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36,255,12), 2)
            list_read_plates.add(lp)
    else:
        for plate in list_plates:
            flag = 0
            x = int(plate[0]) # xmin
            y = int(plate[1]) # ymin
            w = int(plate[2] - plate[0]) # xmax - xmin
            h = int(plate[3] - plate[1]) # ymax - ymin  
            crop_img = frame[y:y+h, x:x+w]
            cv2.rectangle(frame, (int(plate[0]),int(plate[1])), (int(plate[2]),int(plate[3])), color = (0,0,225), thickness = 2)
            lp = ""
            for cc in range(0,2):
                for ct in range(0,2):
                    lp = helper.read_plate(yolo_license_plate, utils_rotate.deskew(crop_img, cc, ct))
                    if lp != "unknown":
                        list_read_plates.add(lp)
                        cv2.putText(frame, lp, (int(plate[0]), int(plate[1]-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36,255,12), 2)
                        flag = 1
                        break
                if flag == 1:
                    break
    return frame

# Determine if input is image or video
ext = os.path.splitext(args.image)[1].lower()
video_exts = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.mpeg', '.mpg'}

if ext in video_exts:
    cap = cv2.VideoCapture(args.image)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.image}")
    frame_index = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if args.stride > 1 and (frame_index % args.stride) != 0:
            out = frame
        else:
            out = process_frame(frame)
        frame_index += 1
        cv2.imshow('frame', out)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
else:
    img = cv2.imread(args.image)
    if img is None:
        # Fallback: try opening as video if imread failed
        cap = cv2.VideoCapture(args.image)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot read image or open video: {args.image}")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            out = process_frame(frame)
            cv2.imshow('frame', out)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()
    else:
        out = process_frame(img)
        cv2.imshow('frame', out)
        cv2.waitKey()
        cv2.destroyAllWindows()