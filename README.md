# AI_Lab_rps
An interactive Rock-Paper-Scissors game powered by dual AI: one uses your webcam to recognize hand gestures, while the other learns your playing habits to predict and counter your next move. The AI gets smarter with every round!

---

## Architecture Overview

- **Vision (`backend/vision.py`)**: Uses MediaPipe `HandLandmarker` to classify webcam hand gestures into `rock`, `paper`, or `scissors`.
- **AI Brain Core (`backend/ai/`)**:
  - `base.py`: Shared `BaseAgent` interface (`choose_move()`, `update()`, `reset()`) that A*, BFS, and DFS agents all implement.
  - `history.py`: `MoveHistory` logger and player-move predictors (`RandomPredictor`, `FrequencyPredictor`, `MarkovPredictor`, `NGramPredictor`, and `AdaptiveEnsemblePredictor`).
  - `astar_agent.py`: `AStarAgent` using A* Search (`f(n) = g(n) + h(n)`) over a multi-round lookahead tree.
- **Backend API (`backend/main.py`)**: FastAPI server with CORS enabled exposing `/play-round`, `/reset`, and `/stats`.
- **Benchmark (`backend/benchmark.py`)**: Automated evaluation comparing BFS, DFS, and A* against simulated player habits.

---

## How the AI Algorithm Works

Each round follows a strict no-cheating loop:
1. **Predict & Search (`choose_move()`)**: Before seeing the player's current move, the AI predicts the probability distribution of the player's next move and runs A* Search to pick the optimal counter-move.
2. **Resolve**: The server compares `player_move` and `ai_move` to determine the round outcome (`win`, `loss`, or `draw` from the AI's perspective).
3. **Learn (`update()`)**: The AI updates its adaptive predictor weights and logs the round into `MoveHistory` (frequency counts, 3×3 Markov matrix, and N-gram tables).

### 1. Player-Move Predictors (`backend/ai/history.py`)

The AI combines four predictors into a probability distribution over `("rock", "paper", "scissors")`:

- **Random Baseline (`RandomPredictor`)**: Outputs a uniform `1/3` probability for each move. Acts as a safety floor against purely random opponents.
- **Frequency Analysis (`FrequencyPredictor`)**: Computes the empirical frequency of each player move with Laplace smoothing (`+0.5`) to exploit players who favor one move overall.
- **1st-Order Markov Chain (`MarkovPredictor`)**: Maintains a **3×3 transition matrix** mapping `previous_player_move -> next_player_move` (e.g., if the player often switches `rock -> paper`). Conditioned on the player's last move with smoothing (`+0.25`), falling back to overall frequencies if that row has no observations.
- **Pattern Recognition (`NGramPredictor`)**: Matches recent player move sequences of length $n \in [2, 4]$ against historical sequences. Longer exact matches receive higher weight ($n^2 \times \text{observations}$), capturing multi-step habits like `rock -> paper -> scissors` or `win-stay / lose-shift` cycles.

### 2. Adaptive Weighting (`AdaptiveEnsemblePredictor`)

Instead of trusting one predictor blindly, `AdaptiveEnsemblePredictor` maintains dynamic weights across `random`, `frequency`, `markov`, and `ngram`:
- Before each round, it snapshots what each predictor would guess.
- After the player's move is revealed, it checks whether each predictor's counter-move (`COUNTER_MOVE[predicted_player_move]`) would have won, drawn, or lost.
- **Winning predictors are boosted** (`*(1 + learning_rate)`), **losing predictors are penalized**, and all weights are decayed (`0.92`), floored (`0.05`), and renormalized to sum to `1.0`.
- If a player switches strategy mid-game, the ensemble automatically shifts weight to whichever predictor adapts fastest.

### 3. A* Search (`backend/ai/astar_agent.py`)

`AStarAgent` models move selection as a shortest-path (minimum expected regret) search over a lookahead horizon of depth $D$ (default $D = 3$ rounds) using a min-heap (`heapq`):

- **Forward Probability Propagation**:
  - Depth $0$ uses the ensemble's predicted player-move distribution $P_0$.
  - Future depths $d > 0$ propagate probabilities forward using the 3×3 Markov transition matrix: $P_d = T^\top P_{d-1}$.
- **Path Cost $g(n)$**:
  - At each depth, the expected step cost of playing AI move $m$ against distribution $P_d$ is:
    $$\text{cost}(m, P_d) = 1 - \big(P_d(\text{loses\_to}(m)) + 0.5 \cdot P_d(m)\big)$$
  - A guaranteed win has cost `0.0`, a draw `0.5`, and a guaranteed loss `1.0`. $g(n)$ is the cumulative expected cost from depth $0$ to $d$.
- **Admissible Heuristic $h(n)$**:
  - For remaining depths $k \in [d, D-1]$, $h(n)$ sums the minimum possible step cost at each future depth:
    $$h(n) = \sum_{k=d}^{D-1} \min_{m \in \{\text{rock, paper, scissors}\}} \text{cost}(m, P_k)$$
  - Because $h(n)$ never overestimates the remaining cost, it is admissible and guides A* (`f(n) = g(n) + h(n)`) to the optimal first move while expanding far fewer nodes than uninformed BFS/DFS.

---

## Running & Testing

### Start the FastAPI Server
```bash
cd backend
uvicorn main:app --reload --port 8000
```

Endpoints:
- `POST /play-round` — Body: `{"player_move": "rock", "algorithm": "astar"}`
- `POST /reset` — Clears session stats, move history, and adaptive weights
- `GET /stats` — Returns win rates, 3×3 Markov transition matrix, adaptive predictor weights, and search metrics

### Run Tests & Benchmark
```bash
# Unit & API tests
pytest -v backend/test_ai_backend.py

# Compare BFS vs. DFS vs. A* across simulated habits
python backend/benchmark.py --rounds 150 --seed 42
```
