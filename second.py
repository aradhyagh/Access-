import cv2
import numpy as np
from ultralytics import YOLO
from collections import deque, Counter
import math
import supervision as sv  # for ByteTrack integration

# -----------------------------
# CONFIG
# -----------------------------
video_path = r"C:\Users\User\Downloads\12044738_3840_2160_30fps.mp4"
save_output = True
output_path = "pose_output_phone_detection.mp4"

MAX_DIST_MATCH = 60
MAX_MISSED_FRAMES = 10
HISTORY_LEN = 8
LABEL_HISTORY_LEN = 25     # ~5 seconds @5 fps
STATIONARY_THR = 1.5
WALKING_THR = 6.0

BOX_COLOR = (0, 255, 0)
TEXT_COLOR = BOX_COLOR
TEXT_SCALE = 1.0
TEXT_THICKNESS = 2

# Define skeleton connection pairs (COCO format for YOLOv8 Pose)
skeleton_pairs = [
    (5, 7), (7, 9),          # Left Arm
    (6, 8), (8, 10),         # Right Arm
    (5, 6),                  # Shoulders
    (11, 12),                # Hips
    (5, 11), (6, 12),        # Body sides
    (11, 13), (13, 15),      # Left Leg
    (12, 14), (14, 16)       # Right Leg
]

# -----------------------------
# LOAD YOLO + ByteTrack
# -----------------------------
model = YOLO("yolov8n-pose.pt")
tracker = sv.ByteTrack()

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("❌ Cannot open video source.")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if save_output:
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
else:
    out = None

# -----------------------------
# TRACK STATE
# -----------------------------
tracks = {}  # track_id → {'centroids': deque, 'label_history': deque}

def euclidean(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def classify_speed(avg_speed):
    if avg_speed < STATIONARY_THR:
        return "Stationary"
    elif avg_speed < WALKING_THR:
        return "Walking"
    else:
        return "Driving"

def weighted_mode(history):
    """Weighted majority vote — recent frames get higher weights"""
    weights = np.arange(1, len(history) + 1)
    items = list(history)
    score = {}
    for w, lbl in zip(weights, items):
        score[lbl] = score.get(lbl, 0) + w
    return max(score, key=score.get)

def calculate_angle(a, b, c):
    """Returns the angle ABC (in degrees) between three points a,b,c"""
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    angle = np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))
    return angle

frame_idx = 0

# -----------------------------
# PROCESS VIDEO
# -----------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_idx += 1

    # -----------------------------
    # YOLO Pose + Tracking
    # -----------------------------
    results = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=0.25, verbose=False)
    if not results or not hasattr(results[0], 'keypoints'):
        continue

    result = results[0]
    boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else []
    ids = result.boxes.id.int().cpu().numpy() if result.boxes.id is not None else []
    keypoints = result.keypoints.xy.cpu().numpy() if result.keypoints is not None else []

    for i, box in enumerate(boxes):
        track_id = int(ids[i]) if len(ids) > i else -1
        if track_id == -1:
            continue

        x_min, y_min, x_max, y_max = box
        cx, cy = int((x_min + x_max) / 2), int((y_min + y_max) / 2)

        # Update track info
        if track_id not in tracks:
            tracks[track_id] = {
                'centroids': deque(maxlen=HISTORY_LEN),
                'label_history': deque(maxlen=LABEL_HISTORY_LEN)
            }
        t = tracks[track_id]
        t['centroids'].append((cx, cy))

        # --- Motion-based cues ---
        avg_speed = 0
        if len(t['centroids']) >= 2:
            dists = [euclidean(t['centroids'][i], t['centroids'][i-1]) for i in range(1, len(t['centroids']))]
            avg_speed = np.mean(dists)

        # --- Pose-based cues ---
        person_kps = keypoints[i]
        hands = [person_kps[j] for j in [9, 10] if j < len(person_kps)]  # right/left wrist
        hands_y = [y for _, y in hands]
        hands_avg_y = np.mean(hands_y) if hands_y else cy

        current_label = classify_speed(avg_speed)

        # Motion confirmation: if almost stationary but hands are higher than mid body (driving posture)
        if current_label == "Stationary" and hands_avg_y < cy * 0.9:
            current_label = "Driving"

        # --- Temporal smoothing (weighted mode) ---
        t['label_history'].append(current_label)
        final_label = weighted_mode(t['label_history'])

        # -----------------------------
        # PHONE USAGE DETECTION LOGIC
        # -----------------------------
        phone_user = False

        try:
            # Left arm indices (5-7-9), Right arm (6-8-10)
            left_shoulder, left_elbow, left_wrist = person_kps[5], person_kps[7], person_kps[9]
            right_shoulder, right_elbow, right_wrist = person_kps[6], person_kps[8], person_kps[10]

            left_angle = calculate_angle(left_shoulder, left_elbow, left_wrist)
            right_angle = calculate_angle(right_shoulder, right_elbow, right_wrist)

            # Check left arm
            if left_angle < 90 and left_wrist[1] < left_shoulder[1]:
                phone_user = True
            # Check right arm
            if right_angle < 90 and right_wrist[1] < right_shoulder[1]:
                phone_user = True
        except Exception:
            pass

        # -----------------------------
        # DRAW RESULTS
        # -----------------------------
        if final_label == "Driving" and phone_user:
            box_color = (0, 0, 255)  # 🔴 Red for "Driving while using phone"
            label_text = "Driving While Using Phone"
        else:
            box_color = BOX_COLOR
            label_text = final_label

        # Bounding box and label
        cv2.rectangle(frame, (int(x_min), int(y_min)), (int(x_max), int(y_max)), box_color, 2)
        cv2.putText(frame, f"{label_text} (ID:{track_id})", (int(x_min), int(y_min)-10),
                    cv2.FONT_HERSHEY_SIMPLEX, TEXT_SCALE, box_color, TEXT_THICKNESS)

        # --- Draw skeleton ---
        for (p1, p2) in skeleton_pairs:
            if p1 < len(person_kps) and p2 < len(person_kps):
                x1, y1 = person_kps[p1]
                x2, y2 = person_kps[p2]
                if x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0:
                    cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)

        # Draw keypoints (joints)
        for (kx, ky) in person_kps:
            if kx > 0 and ky > 0:
                cv2.circle(frame, (int(kx), int(ky)), 3, (0, 255, 255), -1)

    # -----------------------------
    # SHOW / SAVE FRAME
    # -----------------------------
    if save_output:
        out.write(frame)
    cv2.imshow("YOLOv8 Pose + ByteTrack + Phone Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -----------------------------
# CLEANUP
# -----------------------------
cap.release()
if save_output:
    out.release()
cv2.destroyAllWindows()
print("✅ Processing complete.")
if save_output:
    print(f"🎥 Output saved to: {output_path}")
