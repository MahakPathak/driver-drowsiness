import cv2
import mediapipe as mp
import datetime
from alarm import play_alarm
from detection import eye_aspect_ratio, mouth_aspect_ratio
from utils import draw_landmarks

# Mediapipe setup
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5)

# Thresholds
EAR_THRESHOLD = 0.25
MAR_THRESHOLD = 0.65
DROWSY_FRAMES = 15
YAWN_CONSEC_FRAMES = 15

# Frame counters
CLOSED_FRAMES = 0
YAWN_FRAMES = 0

# Event logger
def log_event(event_type):
    with open("events.log", "a") as f:
        f.write(f"{datetime.datetime.now()}, {event_type}\n")

# Video capture
cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # Flip for selfie view
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Face landmarks
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            # Draw landmarks
            draw_landmarks(frame, face_landmarks, w, h)

            # EAR calculation
            EAR_left = eye_aspect_ratio(face_landmarks.landmark, w, h, "left")
            EAR_right = eye_aspect_ratio(face_landmarks.landmark, w, h, "right")
            EAR_avg = (EAR_left + EAR_right) / 2.0

            # MAR calculation
            MAR_avg = mouth_aspect_ratio(face_landmarks.landmark, w, h)

            # Update counters
            if EAR_avg < EAR_THRESHOLD:
                CLOSED_FRAMES += 1
            else:
                CLOSED_FRAMES = 0

            if MAR_avg > MAR_THRESHOLD:
                YAWN_FRAMES += 1
            else:
                YAWN_FRAMES = 0

            # Check for drowsiness
            if CLOSED_FRAMES >= DROWSY_FRAMES:
                log_event("Drowsy")
                play_alarm()
                cv2.putText(frame, "DROWSY!", (50,100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0,0,255), 3)

            # Check for yawning
            if YAWN_FRAMES >= YAWN_CONSEC_FRAMES:
                log_event("Yawn")
                play_alarm()
                cv2.putText(frame, "YAWNING!", (50,150), cv2.FONT_HERSHEY_SIMPLEX, 2, (0,0,255), 3)

            # Debug values
            cv2.putText(frame, f"EAR: {EAR_avg:.2f}", (30,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            cv2.putText(frame, f"MAR: {MAR_avg:.2f}", (30,60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    cv2.imshow("Driver Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
