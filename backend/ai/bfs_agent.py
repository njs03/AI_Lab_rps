"""Breadth-First Search (BFS) AI agent for 5-move RPS."""

from __future__ import annotations

import random
import sys
import time
from collections import deque
from pathlib import Path
from typing import Dict, Optional, Tuple

# Allow running this file directly: python backend/ai/bfs_agent.py
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from ai.base import (
        MOVES,
        BaseAgent,
        build_future_probs,
        expected_step_cost,
        get_result,
    )
    from ai.predictor import MovePredictor
else:
    from .base import (
        MOVES,
        BaseAgent,
        build_future_probs,
        expected_step_cost,
        get_result,
    )
    from .predictor import MovePredictor


class BFSAgent(BaseAgent):
    """Finds the best move using Breadth-First Search over future rounds.

    How BFS works here:
      - We look `lookahead_depth` rounds into the future.
      - We put the starting state in a FIFO queue (deque).
      - We explore all depth-1 moves first, then all depth-2 sequences, etc.
      - At the target depth, we keep the first move that leads to the lowest
        total expected cost (highest expected chance of winning).
    """

    name = "bfs"

    def __init__(
        self,
        lookahead_depth: int = 3,
        seed: Optional[int] = None,
    ) -> None:
        if lookahead_depth < 1:
            raise ValueError("lookahead_depth must be at least 1.")
        self.lookahead_depth = lookahead_depth
        self.predictor = MovePredictor()
        self._rng = random.Random(seed)

    def choose_move(self) -> Dict[str, object]:
        start = time.perf_counter()

        # Step 1: predict the player's move probabilities for each future round.
        initial_probs = self.predictor.predict_next_probs()
        predicted_move = max(MOVES, key=lambda m: initial_probs[m])
        future_probs = build_future_probs(
            initial_probs,
            self.predictor.get_transition_probs(),
            self.lookahead_depth,
        )

        # Step 2: run BFS using a normal queue of (depth, total_cost, first_move).
        queue: deque[Tuple[int, float, Optional[str]]] = deque()
        queue.append((0, 0.0, None))

        best_cost = float("inf")
        best_move: Optional[str] = None
        nodes_expanded = 0

        while queue:
            depth, total_cost, first_move = queue.popleft()
            nodes_expanded += 1

            # Leaf node: check if this path is better than our best so far.
            if depth == self.lookahead_depth:
                if total_cost < best_cost:
                    best_cost = total_cost
                    best_move = first_move
                continue

            # Expand every possible AI move at this round.
            round_probs = future_probs[depth]
            candidate_moves = list(MOVES)
            self._rng.shuffle(candidate_moves)

            for move in candidate_moves:
                step_cost = expected_step_cost(move, round_probs)
                next_cost = total_cost + step_cost
                next_first = move if first_move is None else first_move
                queue.append((depth + 1, next_cost, next_first))

        if best_move is None:
            best_move = self._rng.choice(MOVES)

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return {
            "ai_move": best_move,
            "predicted_player_move": predicted_move,
            "execution_time_ms": round(elapsed_ms, 4),
            "nodes_expanded": nodes_expanded,
        }

    def update(self, player_move: str, ai_move: str, result: str) -> None:
        self.predictor.record(player_move)

    def reset(self) -> None:
        self.predictor.reset()


def _demo() -> None:
    agent = BFSAgent(seed=42)
    sample_moves = ["rock", "paper", "scissors", "water", "fire"] * 4
    wins = draws = losses = 0
    total_nodes = 0
    total_time = 0.0

    print("=== BFS Agent Standalone Demo (20 rounds vs repeating cycle) ===")
    for round_num, player_move in enumerate(sample_moves, start=1):
        decision = agent.choose_move()
        ai_move = str(decision["ai_move"])
        result = get_result(player_move, ai_move)
        agent.update(player_move, ai_move, result)

        if result == "ai_win":
            wins += 1
        elif result == "draw":
            draws += 1
        else:
            losses += 1
        total_nodes += int(decision["nodes_expanded"])
        total_time += float(decision["execution_time_ms"])

        print(
            f"Round {round_num:2d} | You: {player_move:8s} | AI: {ai_move:8s} "
            f"| {result:10s} | nodes={decision['nodes_expanded']}"
        )

    n = len(sample_moves)
    print(
        f"Summary -> W:{wins} D:{draws} L:{losses} | "
        f"avg_nodes={total_nodes / n:.1f} | avg_time={total_time / n:.4f} ms"
    )


if __name__ == "__main__":
    _demo()
