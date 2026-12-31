# AI_Lab_rps

An interactive **5-move Rock-Paper-Scissors** game powered by dual AI:
1. **Vision AI** reads your hand gesture from the webcam using MediaPipe.
2. **Game AI** learns your habits and compares **Random**, **BFS**, **DFS**, and **A\*** to pick the best counter-move.

---

## 5-Move Rules

All 5 moves have equal power: each move beats **2** others, loses to **2**, and draws with itself.

| Move | Hand shape (thumb ignored) | Beats | Loses to |
|---|---|---|---|
| **Rock** | Fist (no fingers up) | Scissors, Fire | Paper, Water |
| **Paper** | Open hand (all 4 up) | Rock, Water | Scissors, Fire |
| **Scissors** | Index + middle | Paper, Water | Rock, Fire |
| **Water** | Index + middle + ring (W) | Rock, Fire | Paper, Scissors |
| **Fire** | Index + pinky (horns) | Paper, Scissors | Rock, Water |

Rules live in one place: `backend/rules.py`.

---

## AI Algorithms (`backend/ai/`)

Every algorithm shares the same interface (`choose_move()`, `update()`, `reset()`), and all search algorithms share the same `MovePredictor` so comparisons are fair.

### How Memory & Learning Work
There is no neural network or saved database — memory lives in RAM inside `backend/ai/predictor.py` and updates immediately after every round (`O(1)`):
- **Frequency** — how often you play each move overall.
- **Markov (1-step)** — after move A, what you usually play next (5×5 table).
- **Short patterns** — repeating 2- and 3-move sequences.

When guessing your next move:
- If your last 2–3 moves match a seen pattern: `45% Pattern + 35% Markov + 20% Frequency`
- Otherwise: `65% Markov + 35% Frequency`

Each candidate AI move is scored with an expected cost from `0.0` (guaranteed win) to `1.0` (guaranteed loss).

### Implemented Agents

| Algorithm | File | How it chooses a move |
|---|---|---|
| **Random** | `backend/ai/random_agent.py` | Picks a random move (baseline). |
| **BFS** | `backend/ai/bfs_agent.py` | Uses a queue (`deque`) to search 3 rounds ahead level by level. |
| **DFS** | `backend/ai/dfs_agent.py` | Uses a stack (`list`) to search deep down one branch before backtracking. |
| **A\*** | `backend/ai/astar_agent.py` | Uses a min-heap (`heapq`) with `f(n) = g(n) + h(n)` and an admissible heuristic to skip weak branches. |

### Run Each Algorithm Independently

Each agent includes a standalone 20-round demo:

```bash
python3 backend/ai/random_agent.py
python3 backend/ai/bfs_agent.py
python3 backend/ai/dfs_agent.py
python3 backend/ai/astar_agent.py
```

---

## Algorithm Comparison (`backend/benchmark.py`)

Run the benchmark across 5 player behaviors (200 rounds each, identical move sequences):

```bash
python3 backend/benchmark.py
```

### Overall Average (all 5 scenarios)

| Algorithm | Win % | Draw % | Loss % | Avg Nodes | Avg Time (ms) |
|---|---|---|---|---|---|
| **Random** | 41.4% | 19.1% | 39.5% | 1.0 | 0.0004 |
| **BFS** | 79.8% | 7.7% | 12.5% | 156.0 | 0.0913 |
| **DFS** | 79.6% | 8.1% | 12.3% | 156.0 | 0.0940 |
| **A\*** | 79.1% | 7.7% | 13.2% | **4.3** | **0.0263** |

### Win % by Scenario

| Scenario | Random | BFS | DFS | A\* |
|---|---|---|---|---|
| Biased (70% `fire`) | 39.5% | 80.0% | 81.0% | 79.5% |
| 5-Move Cycle | 44.0% | 97.5% | 97.5% | 97.0% |
| Transition Habit | 42.5% | 98.0% | 97.5% | 97.0% |
| Strategy Switcher | 39.5% | 89.0% | 88.5% | 88.5% |
| Pure Random | 41.5% | 34.5% | 33.5% | 33.5% |

**Takeaway:** BFS, DFS, and A\* reach roughly the same win rate (~79–80% overall, 97–98% on repeating patterns), while **A\*** expands **~36× fewer nodes** (4.3 vs. 156.0) and runs **~3.5× faster**.

---

## Vision (Member 1)

### How it works
1. OpenCV reads and mirrors webcam frames.
2. MediaPipe Hand Landmarker (float16, CPU) finds 21 hand landmarks. The model downloads automatically to `backend/models/` on first run.
3. A finger counts as "up" when its fingertip is higher on screen (`smaller y`) than its middle joint. Only index, middle, ring, and pinky are used; the thumb is ignored.
4. A 12-frame majority-vote buffer smooths out flickering.
5. In `play_game.py`, a `3, 2, 1, SHOOT!` countdown locks in your move over ~0.7 seconds and sends it to `POST /play-round`.

### Run the Vision Part

**macOS / Ubuntu:**
```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python vision.py
```

**Windows (PowerShell):**
```powershell
cd backend
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
python vision.py
```

To play with the webcam against the mock backend, run in two terminals:
1. `uvicorn mock_backend:app --port 8000`
2. `python play_game.py`

Controls: `SPACE` to play a round, `r`/`b`/`d`/`a` to switch algorithm, `q` to quit.

### Gesture Accuracy Summary

Results are logged in `backend/accuracy_results.txt` (from one user and one webcam):

| Test | Timing | Average accuracy |
|---|---|---|
| Bright light, plain wall | Old | 85.3% |
| Bright light, plain wall, tight fist | Old | 99.8% |
| Messy background | Old | 96.6% |
| Hand far from camera | Old | 89.5% |
| Dim light (3 runs) | Old | 67.8%, 66.9%, 99.6% |
| Bright light, plain wall | New (1s settle) | 100.0% |
| Mixed conditions (dim, messy, far) | New (1s settle) | 100.0% |

### Vision Limitations
- Hand must be upright and facing the camera (because detection compares `y` heights).
- Good lighting and clearly folded/raised fingers give the best results.
- Comparing fingertip-to-wrist distances instead of `y` heights would allow tilted hands.

---

## Project Files

- `backend/rules.py` — 5-move win rules
- `backend/ai/base.py` — shared `BaseAgent` interface and cost helpers
- `backend/ai/predictor.py` — shared online `MovePredictor` (frequency, Markov, patterns)
- `backend/ai/random_agent.py` — Random baseline
- `backend/ai/bfs_agent.py` — Breadth-First Search agent
- `backend/ai/dfs_agent.py` — Depth-First Search agent
- `backend/ai/astar_agent.py` — A\* Search agent
- `backend/benchmark.py` — side-by-side algorithm comparison script
- `backend/vision.py` — MediaPipe gesture detection
- `backend/play_game.py` — webcam game loop and backend client
- `backend/mock_backend.py` — simple random FastAPI backend for testing vision alone
- `backend/accuracy_test.py` — per-frame gesture accuracy test
- `backend/test_gesture.py` — quick terminal print test for `get_stable_gesture()`
