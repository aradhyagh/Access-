import cv2
import torch
import numpy as np
import time
from ultralytics import YOLO

# ========== CONFIGURATION ==========
POSE_MODEL_PATH = "yolov7-w6-pose.pt"       # YOLOv7-w6 pose model
PHONE_MODEL_PATH = "best_phone_yolo.pt"     # custom phone detector
VIDEO_SOURCE = "rtsp://your_cctv_stream"    # CCTV or webcam index

DIST_THRESHOLD = 80      # distance threshold for phone near wrist
ANGLE_THRESHOLD = 90     # elbow bend angle threshold
YELLOW_DURATION = 5.0    # seconds to stay yellow before red
NMS_IOU_THRESH = 0.45    # IoU threshold for non-max suppression

# ========== LOAD MODELS ==========
pose_model = YOLO(POSE_MODEL_PATH)
phone_model = YOLO(PHONE_MODEL_PATH)

# ========== HELPER FUNCTIONS ==========

def euclidean_distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def calculate_angle(a, b, c):
    """Compute angle (in degrees) between three points: a-b-c (with b as vertex)"""
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    angle = np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))
    return angle

def non_max_suppression(boxes, scores, iou_threshold=0.45):
    """Simple NMS implementation for boxes in [x1, y1, x2, y2] format"""
    if len(boxes) == 0:
        return []
    boxes = np.array(boxes)
    scores = np.array(scores)
    indices = scores.argsort()[::-1]
    keep = []
    while len(indices) > 0:
        i = indices[0]
        keep.append(i)
        if len(indices) == 1:
            break
        ious = []
        for j in indices[1:]:
            xx1 = max(boxes[i][0], boxes[j][0])
            yy1 = max(boxes[i][1], boxes[j][1])
            xx2 = min(boxes[i][2], boxes[j][2])
            yy2 = min(boxes[i][3], boxes[j][3])
            inter_area = max(0, xx2 - xx1) * max(0, yy2 - yy1)
            area_i = (boxes[i][2]-boxes[i][0])*(boxes[i][3]-boxes[i][1])
            area_j = (boxes[j][2]-boxes[j][0])*(boxes[j][3]-boxes[j][1])
            iou = inter_area / (area_i + area_j - inter_area + 1e-6)
            ious.append(iou)
        indices = indices[1:][np.array(ious) < iou_threshold]
    return keep

def is_using_phone(person_kpts, phone_boxes):
    """Return True if the person is using a phone based on both conditions."""
    arms = [
        (person_kpts[5], person_kpts[7], person_kpts[9]),   # left
        (person_kpts[6], person_kpts[8], person_kpts[10])   # right
    ]
    for shoulder, elbow, wrist in arms:
        if min(shoulder[2], elbow[2], wrist[2]) < 0.3:
            continue
        wrist_xy = (wrist[0], wrist[1])
        angle = calculate_angle(shoulder[:2], elbow[:2], wrist[:2])
        if angle >= ANGLE_THRESHOLD:
            continue
        for (px1, py1, px2, py2, _) in phone_boxes:
            phone_center = ((px1 + px2) / 2, (py1 + py2) / 2)
            if euclidean_distance(wrist_xy, phone_center) < DIST_THRESHOLD:
                return True
    return False

def compute_iou(boxA, boxB):
    """Compute Intersection-over-Union."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    areaB = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])
    return inter / (areaA + areaB - inter + 1e-6)

# Simple state tracker: {id: {"box": [x1,y1,x2,y2], "start_time": float}}
tracked_users = {}
next_id = 0

def match_to_existing(box, threshold=0.5):
    global next_id
    best_iou, best_id = 0, None
    for pid, data in tracked_users.items():
        iou = compute_iou(box, data["box"])
        if iou > best_iou and iou > threshold:
            best_iou, best_id = iou, pid
    if best_id is not None:
        return best_id
    pid = next_id
    next_id += 1
    return pid

# ========== MAIN LOOP ==========
cap = cv2.VideoCapture(VIDEO_SOURCE)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Detect phones and persons with pose
    phone_results = phone_model.predict(source=frame, conf=0.4, verbose=False)
    pose_results = pose_model.predict(source=frame, conf=0.5, classes=[0], verbose=False)

    # ----- PHONE DETECTIONS + NMS -----
    phone_boxes, phone_scores = [], []
    for r in phone_results:
        for box in r.boxes.xyxy.cpu().numpy():
            x1, y1, x2, y2, conf = box[:5]
            phone_boxes.append([x1, y1, x2, y2])
            phone_scores.append(conf)
    keep_idx = non_max_suppression(phone_boxes, phone_scores, iou_threshold=NMS_IOU_THRESH)
    phone_boxes = [(phone_boxes[i][0], phone_boxes[i][1], phone_boxes[i][2], phone_boxes[i][3], phone_scores[i]) for i in keep_idx]

    # ----- PERSON DETECTIONS + NMS -----
    person_boxes, person_scores, person_kpts_list = [], [], []
    for r in pose_results:
        for box, kpts in zip(r.boxes.xyxy.cpu().numpy(), r.keypoints.data.cpu().numpy()):
            x1, y1, x2, y2, conf = box[:5]
            person_boxes.append([x1, y1, x2, y2])
            person_scores.append(conf)
            person_kpts_list.append(kpts.reshape(-1, 3))
    keep_idx = non_max_suppression(person_boxes, person_scores, iou_threshold=NMS_IOU_THRESH)

    current_time = time.time()
    updated_tracked_users = {}

    for i in keep_idx:
        x1, y1, x2, y2 = person_boxes[i]
        kpts = person_kpts_list[i]
        box = [x1, y1, x2, y2]
        pid = match_to_existing(box)
        using_phone = is_using_phone(kpts, phone_boxes)

        if using_phone:
            if pid not in tracked_users:
                tracked_users[pid] = {"box": box, "start_time": current_time}
            elapsed = current_time - tracked_users[pid]["start_time"]
            color = (0, 255, 255) if elapsed < YELLOW_DURATION else (0, 0, 255)
            label = "Phone (Yellow)" if elapsed < YELLOW_DURATION else "Phone (Red)"
            tracked_users[pid]["box"] = box
        else:
            color = (0, 255, 0)
            label = "No Phone"
            if pid in tracked_users:
                tracked_users.pop(pid, None)

        updated_tracked_users[pid] = {"box": box, "start_time": tracked_users.get(pid, {"start_time": current_time})["start_time"]}

        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(frame, label, (int(x1), int(y1) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    tracked_users = updated_tracked_users

    cv2.imshow("Phone Usage Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
