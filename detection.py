import numpy as np

# Eye landmark indices (Mediapipe Face Mesh)
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Mouth landmark indices
MOUTH = [13, 14, 78, 308]

def euclidean_dist(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def eye_aspect_ratio(landmarks, w, h, side="left"):
    points = LEFT_EYE if side == "left" else RIGHT_EYE

    p1 = (landmarks[points[0]].x * w, landmarks[points[0]].y * h)
    p2 = (landmarks[points[1]].x * w, landmarks[points[1]].y * h)
    p3 = (landmarks[points[2]].x * w, landmarks[points[2]].y * h)
    p4 = (landmarks[points[3]].x * w, landmarks[points[3]].y * h)
    p5 = (landmarks[points[4]].x * w, landmarks[points[4]].y * h)
    p6 = (landmarks[points[5]].x * w, landmarks[points[5]].y * h)

    EAR = (euclidean_dist(p2,p6) + euclidean_dist(p3,p5)) / (2.0 * euclidean_dist(p1,p4))
    return EAR

def mouth_aspect_ratio(landmarks, w, h):
    top_lip = (landmarks[MOUTH[0]].x * w, landmarks[MOUTH[0]].y * h)
    bottom_lip = (landmarks[MOUTH[1]].x * w, landmarks[MOUTH[1]].y * h)
    left_corner = (landmarks[MOUTH[2]].x * w, landmarks[MOUTH[2]].y * h)
    right_corner = (landmarks[MOUTH[3]].x * w, landmarks[MOUTH[3]].y * h)

    MAR = euclidean_dist(top_lip, bottom_lip) / euclidean_dist(left_corner, right_corner)
    return MAR
