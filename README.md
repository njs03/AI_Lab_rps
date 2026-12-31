# AI_Lab_rps
An interactive Rock-Paper-Scissors game powered by dual AI: one uses your webcam to recognize hand gestures, while the other learns your playing habits to predict and counter your next move. The AI gets smarter with every round!


## Vision (Member 1)

### How it works

1. OpenCV reads webcam frames, and each frame is mirrored for a natural view.
2. MediaPipe Hand Landmarker (float16 model, CPU only) finds 21 landmarks on one hand. The model downloads automatically on the first run.
3. A finger counts as "up" when its fingertip is higher on the screen (smaller y) than its middle joint. Only the index, middle, ring and pinky fingers are used. The thumb is ignored.
4. The four finger states form a pattern that is looked up in a table:

| Move | Hand shape | Fingers up (index, middle, ring, pinky) |
|---|---|---|
| Rock | Fist | none |
| Paper | Open hand | all four |
| Scissors | Two fingers | index + middle |
| Water | Three fingers (letter W) | index + middle + ring |
| Fire | Horns | index + pinky |

5. Debouncing: the last 12 frame results are kept, and the most common one is used, so the label does not flicker.
6. Countdown lock-in: after 3, 2, 1, SHOOT! the buffer is cleared, about 0.7 seconds of frames are collected, and the most common gesture becomes the player's move.
7. Backend connection: the locked-in move is sent to `POST /play-round` as `{"player_move": "...", "algorithm": "..."}`, and the result, AI move and score are shown on the video.

### Files

- `backend/vision.py`: gesture detection and `GestureReader.get_stable_gesture(frame)`
- `backend/play_game.py`: countdown, webcam game and backend connection
- `backend/rules.py`: win rules for the 5 moves
- `backend/mock_backend.py`: fake backend for testing the vision part alone
- `backend/accuracy_test.py`: measures per-frame accuracy for each gesture
- `backend/test_gesture.py`: prints the stable gesture for each frame

### Run the vision part

Windows (PowerShell):

```
cd backend
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
python vision.py
```

Ubuntu:

```
sudo apt install -y python3-venv python3-pip libgl1 libglib2.0-0 v4l-utils
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python vision.py
```

Play with the backend: start a backend with `uvicorn mock_backend:app --port 8000` (or the real `main:app`), then run `python play_game.py` in a second terminal. Press SPACE to play a round, r/b/d/a to choose the algorithm, and q to quit.

### Gesture accuracy

`accuracy_test.py` shows each of the 5 gestures in turn and counts how many frames are classified correctly. Results are saved in `backend/accuracy_results.txt`.

| Test | Timing | Average accuracy |
|---|---|---|
| Bright light, plain wall | Old | 85.3% (rock 63.1%, fire 74.5%) |
| Bright light, plain wall, tight fist | Old | 99.8% |
| Messy background | Old | 96.6% (rock 82.8%) |
| Hand far from camera | Old | 89.5% (rock 50.6%) |
| Dim light, three runs | Old | 67.8%, 66.9%, 99.6% |
| Bright light, plain wall | New | 100.0% |
| Single mixed-conditions run (dim light, messy background, far from camera) | New | 100.0% |

"Old" timing counted every frame right after the HOLD cue. "New" timing ignores the first second after the cue, so a slow start is not counted as an error.

What we observed:

- Rock was the weakest gesture in the old tests. It is the first gesture in the test, so a late start probably played a part. A loose fist can also leave a fingertip slightly raised.
- In dim light, paper and water were sometimes mixed up, probably because the pinky is hard to see.
- Accuracy rose from 85.3% to 99.8% when fingers were fully folded or fully raised, and the new timing reached 100% in bright light.
- These results come from one user and one webcam, so they may differ for other people and cameras.
- In the game, a majority vote over the last 12 frames reduces the effect of single wrong frames.

### Limitations and future work

- The hand must be upright and facing the camera, because the method compares heights on the screen.
- Fingers should be clearly folded or raised.
- Good lighting gives the best results.
- A possible improvement is to compare each fingertip's distance from the wrist instead of its height, so tilted hands also work.