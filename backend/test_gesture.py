import cv2
from vision import GestureReader

reader = GestureReader()
cap = cv2.VideoCapture(0)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    move = reader.get_stable_gesture(frame)
    print(move)

    cv2.imshow("Test (press q to quit)", frame)
    if (cv2.waitKey(1) & 0xFF) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
reader.close()