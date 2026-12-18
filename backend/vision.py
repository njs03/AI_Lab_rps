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


def ensure_model() -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists():
        print("Downloading MediaPipe hand_landmarker.task (~12 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print(f"Saved model to {MODEL_PATH}")
    return MODEL_PATH


def classify_rps(landmarks) -> str:
    """Classify Rock / Paper / Scissors from 21 hand landmarks."""
    fingers_extended = {
        "index": landmarks[8].y < landmarks[6].y,
        "middle": landmarks[12].y < landmarks[10].y,
        "ring": landmarks[16].y < landmarks[14].y,
        "pinky": landmarks[20].y < landmarks[18].y,
    }
    count = sum(fingers_extended.values())

    if count == 0:
        return "rock"
    if count >= 4:
        return "paper"
    if (
        fingers_extended["index"]
        and fingers_extended["middle"]
        and not fingers_extended["ring"]
        and not fingers_extended["pinky"]
    ):
        return "scissors"
    return "unknown"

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

    def get_stable_gesture(self, frame):
        """Give it a webcam frame. Returns 'rock', 'paper', 'scissors' or None."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int((time.time() - self.start) * 1000)
        result = self.detector.detect_for_video(mp_image, ts)

        if result.hand_landmarks:
            gesture = classify_rps(result.hand_landmarks[0])
            if gesture != "unknown":
                self.recent.append(gesture)

        if not self.recent:
            return None
        return max(set(self.recent), key=self.recent.count)

    def close(self):
        self.detector.close()
        
def main():
    model_path = ensure_model()

    base_options = python.BaseOptions(model_asset_path=str(model_path))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0).")

    recent_moves = deque(maxlen=12)  # keeps the last 12 results
    start_time = time.time()

    with vision.HandLandmarker.create_from_options(options) as detector:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            timestamp_ms = int((time.time() - start_time) * 1000)
            result = detector.detect_for_video(mp_image, timestamp_ms)

            current_label = "no hand"

            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                gesture = classify_rps(hand)
                if gesture != "unknown":
                    recent_moves.append(gesture)

                h, w, _ = frame.shape
                for lm in hand:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)

                if recent_moves:
                    current_label = max(set(recent_moves), key=recent_moves.count)

            cv2.putText(
                frame,
                f"Move: {current_label.upper()}",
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


if __name__ == "__main__":
    main()