import time
import urllib.request
from pathlib import Path
from collections import deque

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "hand_landmarker.task"

GESTURES = {
    (False, False, False, False): "rock",
    (True, True, True, True): "paper",
    (True, True, False, False): "scissors",
    (True, True, True, False): "water",
    (True, False, False, True): "fire",
}


def ensure_model() -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists():
        print("Downloading MediaPipe hand_landmarker.task (~12 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print(f"Saved model to {MODEL_PATH}")
    return MODEL_PATH


def classify_rps(landmarks) -> str:
    pattern = (
        landmarks[8].y < landmarks[6].y,
        landmarks[12].y < landmarks[10].y,
        landmarks[16].y < landmarks[14].y,
        landmarks[20].y < landmarks[18].y,
    )
    return GESTURES.get(pattern, "unknown")


def draw_hand(frame, hand):
    if hand is None:
        return
    h, w, _ = frame.shape
    for lm in hand:
        cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (0, 255, 0), -1)


class GestureReader:
    def __init__(self):
        model_path = ensure_model()
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.recent = deque(maxlen=12)
        self.start = time.time()
        self.last_hand = None
        self.last_raw = None
        self.missed = 0

    def get_stable_gesture(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int((time.time() - self.start) * 1000)
        result = self.detector.detect_for_video(mp_image, ts)

        self.last_raw = None
        if result.hand_landmarks:
            self.missed = 0
            self.last_hand = result.hand_landmarks[0]
            gesture = classify_rps(self.last_hand)
            self.last_raw = gesture
            if gesture != "unknown":
                self.recent.append(gesture)
        else:
            self.last_hand = None
            self.missed += 1
            if self.missed > 10:
                self.recent.clear()

        if not self.recent:
            return None
        return max(set(self.recent), key=self.recent.count)

    def reset(self):
        self.recent.clear()
        self.missed = 0

    def close(self):
        self.detector.close()


def main():
    reader = GestureReader()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0).")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        move = reader.get_stable_gesture(frame)
        draw_hand(frame, reader.last_hand)

        label = move.upper() if move else "NO HAND"
        cv2.putText(
            frame,
            f"Move: {label}",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 255),
            3,
            cv2.LINE_AA,
        )

        cv2.imshow("Mind-Reading RPS - Vision", frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    reader.close()


if __name__ == "__main__":
    main()