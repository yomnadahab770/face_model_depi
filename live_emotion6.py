# =======================
# FIX for NumPy 2.0 compatibility
# =======================
import numpy as np
if not hasattr(np, 'complex_'):
    np.complex_ = np.complex128
if not hasattr(np, 'complex'):
    np.complex = np.complex128

# =======================
# Imports
# =======================
import cv2
import time
import winsound
import mediapipe as mp
import requests
import threading
import os
from collections import deque
from datetime import datetime
from tensorflow.keras.models import load_model, model_from_json

# =======================
# Telegram Settings
# =======================
TELEGRAM_BOT_TOKEN = "8721799709:AAE2EM3jUa1mBJW1Q8SXn112by44YOsIn8M"
TELEGRAM_CHAT_ID = "-1003675498443"    # تأكد من عدم وجود مسافة قبل الرقم
SEND_TELEGRAM = True

# =======================
# Model Info
# =======================
print("[INFO] Model Accuracy: ~66.4% | F1-Score: ~0.65")
print("[INFO] System designed for multi-person monitoring (up to 3 faces)")

# =======================
# MediaPipe Setup
# =======================
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=3, refine_landmarks=True,
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=4,
                       min_detection_confidence=0.5, min_tracking_confidence=0.5)

# =======================
# Load Emotion Model
# =======================
try:
    with open('fer.json', 'r') as json_file:
        loaded_model_json = json_file.read()
    emotion_model = model_from_json(loaded_model_json)
    emotion_model.load_weights("fer.h5")
    print("[INFO] Loaded improved emotion model")
except Exception as e:
    print(f"[ERROR] Falling back to original model: {e}")
    emotion_model = load_model("fer2013_mini_XCEPTION.119-0.65.hdf5", compile=False)

emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# =======================
# Face Detector
# =======================
face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# =======================
# Person Tracker Class
# =======================
class PersonTracker:
    def __init__(self, person_id, bbox):
        self.id = person_id
        self.bbox = bbox
        self.emotion_history = deque(maxlen=15)
        self.eye_pain_history = deque(maxlen=15)
        self.chest_clutch_start_time = None
        self.chest_alert_sent = False

    def update_bbox(self, bbox):
        self.bbox = bbox

    def get_center(self):
        x, y, w, h = self.bbox
        return (x + w//2, y + h//2)

    def get_chest_region(self, frame_shape):
        """تقدير منطقة الصدر أسفل الوجه (إحداثيات نسبية 0-1)"""
        x, y, w, h = self.bbox
        # مركز الصدر: نفس منتصف الوجه أفقياً، و 70% من ارتفاع الوجه
        chest_x = (x + w/2) / frame_shape[1]
        chest_y = (y + h * 0.7) / frame_shape[0]
        # نصف عرض الصدر ~ 40% من عرض الوجه
        chest_half_width = (w * 0.4) / frame_shape[1]
        return chest_x, chest_y, chest_half_width

# =======================
# Helper Functions
# =======================
def iou(bbox1, bbox2):
    x1, y1, w1, h1 = bbox1
    x2, y2, w2, h2 = bbox2
    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1+w1, x2+w2)
    yi2 = min(y1+h1, y2+h2)
    inter = max(0, xi2-xi1) * max(0, yi2-yi1)
    area1 = w1*h1
    area2 = w2*h2
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0

def send_telegram_alert(message, image_path=None):
    if not SEND_TELEGRAM:
        return
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        requests.post(url, data={"chat_id": TELEGRAM_CHAT_ID, "text": f"🚨 {message}"}, timeout=10)
        if image_path and os.path.exists(image_path):
            url_photo = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
            with open(image_path, 'rb') as photo:
                requests.post(url_photo, data={"chat_id": TELEGRAM_CHAT_ID, "caption": f"🚨 {message}"},
                              files={'photo': photo}, timeout=20)
        print("[TELEGRAM] Alert sent.")
    except Exception as e:
        print(f"[TELEGRAM ERROR] {e}")

# =======================
# Main Setup
# =======================
cap = cv2.VideoCapture(0)
print("[INFO] AURA Multi-Person Smart System Started - Hand on Chest Monitoring")
print("Press ESC to exit")

active_persons = {}      # id -> PersonTracker
next_person_id = 0

# Recording globals
recording = False
out_video = None
record_start_time = None
RECORD_DURATION = 5

def start_recording(frame, prefix="event"):
    global recording, out_video, record_start_time
    if not recording:
        video_path = f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.avi"
        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        out_video = cv2.VideoWriter(video_path, fourcc, 20.0, (frame.shape[1], frame.shape[0]))
        recording = True
        record_start_time = time.time()
        print(f"[RECORDING] Started: {video_path}")

# =======================
# Main Loop
# =======================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results_mesh = face_mesh.process(rgb)
    results_hands = hands.process(rgb)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    current_time = time.time()

    # ------------------- Update / Create Persons -------------------
    matched_ids = set()
    for (x, y, w, h) in faces:
        bbox = (x, y, w, h)
        best_iou = 0.3
        best_id = None
        for pid, person in active_persons.items():
            iou_val = iou(person.bbox, bbox)
            if iou_val > best_iou:
                best_iou = iou_val
                best_id = pid
        if best_id is not None:
            active_persons[best_id].update_bbox(bbox)
            matched_ids.add(best_id)
        else:
            active_persons[next_person_id] = PersonTracker(next_person_id, bbox)
            matched_ids.add(next_person_id)
            next_person_id += 1

    # Remove lost persons
    for pid in list(active_persons.keys()):
        if pid not in matched_ids:
            del active_persons[pid]

    # ------------------- Map FaceMesh landmarks to faces -------------------
    face_landmarks_map = {}
    if results_mesh.multi_face_landmarks:
        for face_lms in results_mesh.multi_face_landmarks:
            nose = face_lms.landmark[1]
            nx, ny = int(nose.x * frame.shape[1]), int(nose.y * frame.shape[0])
            min_dist = float('inf')
            closest_bbox = None
            for (x, y, w, h) in faces:
                cx = x + w//2
                cy = y + h//2
                dist = (cx - nx)**2 + (cy - ny)**2
                if dist < min_dist:
                    min_dist = dist
                    closest_bbox = (x, y, w, h)
            if closest_bbox:
                face_landmarks_map[closest_bbox] = face_lms

    # ------------------- Process Each Person -------------------
    for pid, person in active_persons.items():
        x, y, w, h = person.bbox

        # ---- Emotion Recognition ----
        face_roi = gray[y:y+h, x:x+w]
        if face_roi.size == 0:
            continue
        face_roi = cv2.resize(face_roi, (48, 48)).astype("float32") / 255.0
        face_roi = np.expand_dims(np.expand_dims(face_roi, axis=0), axis=-1)

        preds = emotion_model.predict(face_roi, verbose=0)[0]
        emotion_idx = np.argmax(preds)
        confidence = preds[emotion_idx]

        if confidence < 0.25:
            emotion = "Neutral"
            emotion_idx = emotion_labels.index("Neutral")
        else:
            emotion = emotion_labels[emotion_idx]

        person.emotion_history.append(emotion)
        final_emotion = max(set(person.emotion_history), key=person.emotion_history.count) if person.emotion_history else "Neutral"

        # ---- Eye Pain Score ----
        eye_pain_score = 0.0
        face_lms = face_landmarks_map.get(person.bbox)
        if face_lms:
            left_eye_h = face_lms.landmark[159].y - face_lms.landmark[145].y
            right_eye_h = face_lms.landmark[386].y - face_lms.landmark[374].y
            avg_eye_h = (left_eye_h + right_eye_h) / 2
            if avg_eye_h < 0.012:
                eye_pain_score = 10.0
            elif avg_eye_h < 0.02:
                eye_pain_score = 7.0
            elif avg_eye_h < 0.03:
                eye_pain_score = 4.0
            if final_emotion == "Happy" and confidence > 0.3:
                eye_pain_score *= 0.1
        person.eye_pain_history.append(eye_pain_score)
        smoothed_eye_pain = np.mean(person.eye_pain_history) if person.eye_pain_history else 0.0

        # ---- Health State ----
        health_state = "NORMAL"
        color = (0, 255, 0)
        if smoothed_eye_pain > 6 and confidence < 0.3:
            health_state = "POSSIBLE PHYSICAL PAIN"
            color = (0, 0, 255)

        # ---- Draw Face Info ----
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, f"P{pid} Emo:{final_emotion} ({confidence*100:.1f}%)", (x, y-45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(frame, f"State:{health_state}", (x, y-25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(frame, f"Pain:{smoothed_eye_pain:.1f}", (x, y-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # ---- Emotion Probabilities Bars (under face) ----
        bar_y = y + h + 20
        cv2.putText(frame, f"P{pid} Probs:", (x, bar_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        for i, prob in enumerate(preds):
            label = emotion_labels[i][:7]
            bar_length = int(120 * prob)
            bar_color = (0, 0, 255) if i == emotion_idx else (100, 100, 100)
            cv2.rectangle(frame, (x, bar_y + i*15), (x + bar_length, bar_y + i*15 + 10), bar_color, -1)
            cv2.putText(frame, f"{label}: {prob*100:.1f}%", (x + 125, bar_y + i*15 + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)

    # ------------------- Chest Clutch Detection for All Persons (using Hands) -------------------
    chest_clutch_active = False
    if results_hands.multi_hand_landmarks:
        for hand_lms in results_hands.multi_hand_landmarks:
            wrist = hand_lms.landmark[mp_hands.HandLandmark.WRIST]
            wx, wy = wrist.x, wrist.y
            # Find closest person based on chest region
            best_person = None
            best_dist = float('inf')
            for pid, person in active_persons.items():
                chest_x, chest_y, chest_half_width = person.get_chest_region(frame.shape)
                # Check if wrist inside chest bounding box (square)
                if abs(wx - chest_x) < chest_half_width and abs(wy - chest_y) < chest_half_width:
                    dist = (wx - chest_x)**2 + (wy - chest_y)**2
                    if dist < best_dist:
                        best_dist = dist
                        best_person = person
            if best_person is not None:
                chest_clutch_active = True
                # Update timer for this person
                if best_person.chest_clutch_start_time is None:
                    best_person.chest_clutch_start_time = current_time
                duration = current_time - best_person.chest_clutch_start_time
                cv2.putText(frame, f"P{best_person.id} Hand on chest: {duration:.1f}s", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,139), 2)

                if duration >= 5 and not best_person.chest_alert_sent:
                    best_person.chest_alert_sent = True
                    msg = f"Person {best_person.id} HAND ON CHEST FOR 5+ SECONDS! Possible heart issue."
                    snap_path = f"chest_alert_p{best_person.id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                    # Crop face area of that person
                    x,y,w,h = best_person.bbox
                    face_crop = frame[y:y+h, x:x+w]
                    cv2.imwrite(snap_path, face_crop)
                    threading.Thread(target=send_telegram_alert, args=(msg, snap_path)).start()
                    start_recording(frame, f"chest_p{best_person.id}")

    # ------------------- Reset timers for persons without hand on chest -------------------
    for person in active_persons.values():
        if person.chest_clutch_start_time is not None:
            # If no hand is currently on this person (we need to check if this person was the best_person above)
            # We'll use a flag: we already know chest_clutch_active is True if any hand matched any person.
            # To know which person, we need to store the person who got the hand.
            # Simpler: in loop above, we set a flag per person. We'll restructure:
            pass
    # Better: reset all persons first, then set active ones in the hand loop
    # Let's restructure chest clutch part properly:

    # Reset all chest timers initially
    for person in active_persons.values():
        person.hand_on_chest_this_frame = False   # we'll add this attribute

    if results_hands.multi_hand_landmarks:
        for hand_lms in results_hands.multi_hand_landmarks:
            wrist = hand_lms.landmark[mp_hands.HandLandmark.WRIST]
            wx, wy = wrist.x, wrist.y
            best_person = None
            best_dist = float('inf')
            for person in active_persons.values():
                chest_x, chest_y, chest_half_width = person.get_chest_region(frame.shape)
                if abs(wx - chest_x) < chest_half_width and abs(wy - chest_y) < chest_half_width:
                    dist = (wx - chest_x)**2 + (wy - chest_y)**2
                    if dist < best_dist:
                        best_dist = dist
                        best_person = person
            if best_person is not None:
                best_person.hand_on_chest_this_frame = True

    # Now update timers based on flag
    for person in active_persons.values():
        if getattr(person, 'hand_on_chest_this_frame', False):
            if person.chest_clutch_start_time is None:
                person.chest_clutch_start_time = current_time
            duration = current_time - person.chest_clutch_start_time
            cv2.putText(frame, f"P{person.id} Hand on chest: {duration:.1f}s", (10, 60 + person.id*25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,139), 2)
            if duration >= 5 and not person.chest_alert_sent:
                person.chest_alert_sent = True
                msg = f"Person {person.id} HAND ON CHEST FOR 5+ SECONDS! Possible heart issue."
                snap_path = f"chest_alert_p{person.id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                x,y,w,h = person.bbox
                face_crop = frame[y:y+h, x:x+w]
                cv2.imwrite(snap_path, face_crop)
                threading.Thread(target=send_telegram_alert, args=(msg, snap_path)).start()
                start_recording(frame, f"chest_p{person.id}")
        else:
            # Reset if hand removed
            if person.chest_clutch_start_time is not None:
                person.chest_clutch_start_time = None
                person.chest_alert_sent = False
                person.eye_pain_history.clear()
                person.emotion_history.clear()
                cv2.putText(frame, f"P{person.id} Hand removed - reset", (10, 90 + person.id*25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)

    # ------------------- Recording Management -------------------
    if recording and (current_time - record_start_time > RECORD_DURATION):
        recording = False
        if out_video:
            out_video.release()
            out_video = None
            print("[RECORDING] Stopped")
    if recording and out_video is not None:
        out_video.write(frame)

    # ------------------- Display -------------------
    cv2.imshow("AURA - Multi-Person Smart Monitoring", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

# Cleanup
if out_video:
    out_video.release()
cap.release()
cv2.destroyAllWindows()
face_mesh.close()
hands.close()
print("[INFO] System closed.")