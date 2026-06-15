"""
Real-Time Face Detection using OpenCV

This script captures video from a webcam and detects faces in real time
using a Haar Cascade classifier.
Press 'q' to quit the application.
"""
#---------- import package ----------

import cv2
import os

# ---------- Configuration ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CASCADE_PATH = os.path.join(BASE_DIR, "..", "model", "haarcascade_frontalface_default.xml")
CAMERA_INDEX = 0


def load_face_detector(cascade_path: str):
    """Load Haar Cascade model for face detection."""
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    if face_cascade.empty():
        raise IOError(f"Failed to load cascade file: {cascade_path}")
    return face_cascade



def start_camera(index: int):
    """Initialize webcam capture."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera.")
    return cap


def main():
    """Run real-time face detection."""
face_detector = load_face_detector(CASCADE_PATH)
cap = start_camera(CAMERA_INDEX)


while True:
    ret, fr = cap.read()
    if not ret or fr is None:
        continue 
    gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )
    for (x, y, w, h) in faces:
        cv2.rectangle(fr, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imshow("Face detection (press q to quit)", fr)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()