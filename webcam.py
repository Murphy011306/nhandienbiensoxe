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
    import torch.nn as nn  # for container classes used inside checkpoints
    torch.serialization.add_safe_globals([Yolov5Model, nn.Sequential])
except Exception:
    pass

# Force torch.load to default to weights_only=False for compatibility with older checkpoints
_orig_torch_load = torch.load
def _torch_load_compat(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _orig_torch_load(*args, **kwargs)
torch.load = _torch_load_compat  # type: ignore

# args
ap = argparse.ArgumentParser()
ap.add_argument('--src', default='0', help='camera index (e.g., 0/1) hoặc đường dẫn video')
ap.add_argument('--imgsz', type=int, default=416, help='kích thước suy luận: 320/416/512/640')
ap.add_argument('--stride', type=int, default=2, help='bỏ qua frame: xử lý mỗi N-th frame (>=1)')
ap.add_argument('--width', type=int, default=640, help='camera width (nếu là webcam)')
ap.add_argument('--height', type=int, default=360, help='camera height (nếu là webcam)')
ap.add_argument('--fast', action='store_true', help='dùng model nano nếu có')
args = ap.parse_args()

# chọn model
det_path = 'model/LP_detector.pt'
ocr_path = 'model/LP_ocr.pt'
if args.fast:
    if os.path.exists('model/LP_detector_nano_61.pt'):
        det_path = 'model/LP_detector_nano_61.pt'
    if os.path.exists('model/LP_ocr_nano_62.pt'):
        ocr_path = 'model/LP_ocr_nano_62.pt'

# load model
yolo_LP_detect = torch.hub.load('yolov5', 'custom', path=det_path, force_reload=True, source='local')
yolo_license_plate = torch.hub.load('yolov5', 'custom', path=ocr_path, force_reload=True, source='local')
yolo_license_plate.conf = 0.60

prev_frame_time = 0
new_frame_time = 0

# mở nguồn video/webcam
src = args.src
if src.isdigit():
    vid = cv2.VideoCapture(int(src))
    # giảm độ phân giải để tăng tốc
    vid.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    vid.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    vid.set(cv2.CAP_PROP_BUFFERSIZE, 1)
else:
    vid = cv2.VideoCapture(src)

if not vid.isOpened():
    raise RuntimeError(f"Không mở được nguồn video/webcam: {args.src}")

frame_index = 0
while True:
    ret, frame = vid.read()
    if not ret or frame is None:
        # tiếp tục đọc nếu camera chưa sẵn sàng hoặc file đến cuối
        if not ret:
            break
        continue

    # bỏ qua frame để tăng FPS
    if args.stride > 1 and (frame_index % args.stride) != 0:
        out_frame = frame
    else:
        plates = yolo_LP_detect(frame, size=args.imgsz)
        list_plates = plates.pandas().xyxy[0].values.tolist()
        list_read_plates = set()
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
        out_frame = frame
    new_frame_time = time.time()
    fps = 1/(new_frame_time-prev_frame_time) if prev_frame_time != 0 else 0
    prev_frame_time = new_frame_time
    fps = int(fps)
    cv2.putText(out_frame, str(fps), (7, 70), cv2.FONT_HERSHEY_SIMPLEX, 3, (100, 255, 0), 3, cv2.LINE_AA)
    cv2.imshow('frame', out_frame)
    frame_index += 1
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

vid.release()
cv2.destroyAllWindows()