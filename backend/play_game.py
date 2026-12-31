import json
import time
import urllib.error
import urllib.request

import cv2

from vision import GestureReader, draw_hand

API_URL = "http://localhost:8000/play-round"
ALGORITHM_KEYS = {
    ord("r"): "random",
    ord("b"): "bfs",
    ord("d"): "dfs",
    ord("a"): "astar",
}
COLLECT_SECONDS = 0.7
RESULT_SECONDS = 4.0


def send_move(player_move, algorithm):
    data = json.dumps({"player_move": player_move, "algorithm": algorithm}).encode("utf-8")
    request = urllib.request.Request(
        API_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError):
        return None


def result_lines(player_move, response, algorithm):
    names = {"player_win": "YOU WIN!", "ai_win": "AI WINS!", "draw": "DRAW"}
    outcome = names.get(response.get("result"), str(response.get("result")))
    score = response.get("score", {})
    return [
        outcome,
        f"You: {player_move.upper()}   AI: {str(response.get('ai_move')).upper()}",
        f"Score  You {score.get('player', 0)} - AI {score.get('ai', 0)} - Draw {score.get('draw', 0)}",
        f"{algorithm.upper()} | {response.get('execution_time_ms')} ms | {response.get('nodes_expanded')} nodes",
    ]


def draw_center(frame, text, scale=4.0, color=(0, 255, 255), thickness=8):
    h, w, _ = frame.shape
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.putText(
        frame,
        text,
        ((w - tw) // 2, (h + th) // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_lines(frame, lines, start_y=90):
    for i, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (20, start_y + i * 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )


def main():
    reader = GestureReader()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0).")

    algorithm = "astar"
    state = "idle"
    state_start = time.time()
    info = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        move = reader.get_stable_gesture(frame)
        draw_hand(frame, reader.last_hand)
        elapsed = time.time() - state_start

        if state == "countdown":
            step = int(elapsed)
            if step < 3:
                draw_center(frame, str(3 - step))
            else:
                state = "collect"
                state_start = time.time()
                reader.reset()

        elif state == "collect":
            draw_center(frame, "SHOOT!", scale=3.0, color=(0, 0, 255))
            if elapsed >= COLLECT_SECONDS:
                if move is None:
                    info = ["No hand detected.", "Press SPACE to try again."]
                else:
                    response = send_move(move, algorithm)
                    if response is None:
                        info = [
                            f"You played: {move.upper()}",
                            "Backend not reachable.",
                            "Is uvicorn running on port 8000?",
                        ]
                    else:
                        info = result_lines(move, response, algorithm)
                state = "result"
                state_start = time.time()

        elif state == "result":
            draw_lines(frame, info)
            if elapsed >= RESULT_SECONDS:
                state = "idle"

        else:
            draw_center(frame, "Press SPACE to play", scale=1.5, thickness=3)

        label = move.upper() if move else "NO HAND"
        cv2.putText(
            frame,
            f"Detected: {label}   Algorithm: {algorithm.upper()}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        h = frame.shape[0]
        cv2.putText(
            frame,
            "SPACE=play  r/b/d/a=algorithm  q=quit",
            (20, h - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

        cv2.imshow("Mind-Reading RPS Arena", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" ") and state in ("idle", "result"):
            state = "countdown"
            state_start = time.time()
        if key in ALGORITHM_KEYS and state in ("idle", "result"):
            algorithm = ALGORITHM_KEYS[key]

    cap.release()
    cv2.destroyAllWindows()
    reader.close()


if __name__ == "__main__":
    main()