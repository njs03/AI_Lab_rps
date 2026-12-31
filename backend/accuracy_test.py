import time

import cv2

from vision import GestureReader, draw_hand

MOVES = ["rock", "paper", "scissors", "water", "fire"]
PREPARE_SECONDS = 5
SAMPLE_SECONDS = 5
SETTLE_SECONDS = 1


def main():
    condition = input("Describe this test (e.g. bright light, plain wall): ").strip()

    reader = GestureReader()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0).")

    rows = []
    quit_now = False

    for target in MOVES:
        start = time.time()
        total = 0
        correct = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                quit_now = True
                break

            frame = cv2.flip(frame, 1)
            reader.get_stable_gesture(frame)
            draw_hand(frame, reader.last_hand)
            elapsed = time.time() - start

            if elapsed < PREPARE_SECONDS:
                text = f"Get ready: {target.upper()} in {int(PREPARE_SECONDS - elapsed) + 1}"
            elif elapsed < PREPARE_SECONDS + SAMPLE_SECONDS:
                text = f"HOLD {target.upper()}"
                if elapsed >= PREPARE_SECONDS + SETTLE_SECONDS:
                    total += 1
                    if reader.last_raw == target:
                        correct += 1
            else:
                break

            cv2.putText(
                frame,
                text,
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 255, 255),
                3,
                cv2.LINE_AA,
            )
            cv2.imshow("Accuracy test (q to stop)", frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                quit_now = True
                break

        if quit_now:
            break
        accuracy = 100 * correct / total if total else 0
        rows.append((target, total, correct, accuracy))

    cap.release()
    cv2.destroyAllWindows()
    reader.close()

    lines = [f"Condition: {condition}", "Gesture | Frames | Correct | Accuracy"]
    for target, total, correct, accuracy in rows:
        lines.append(f"{target:9}| {total:7}| {correct:8}| {accuracy:.1f}%")
    if rows:
        overall = sum(r[3] for r in rows) / len(rows)
        lines.append(f"Average accuracy: {overall:.1f}%")
    lines.append("")

    text = "\n".join(lines)
    print(text)
    with open("accuracy_results.txt", "a", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()