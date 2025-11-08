import cv2

def draw_landmarks(frame, face_landmarks, w, h):
    for lm in face_landmarks.landmark:
        x, y = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (x, y), 1, (0,255,0), -1)
