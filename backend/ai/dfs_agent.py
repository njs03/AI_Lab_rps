"""Depth-First Search (DFS) AI agent for 5-move RPS."""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Allow running this file directly: python backend/ai/dfs_agent.py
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


class DFSAgent(BaseAgent):
    """Finds the best move using Depth-First Search over future rounds.

    How DFS works here:
      - We look `lookahead_depth` rounds into the future.
      - We put the starting state on a LIFO stack (Python list).
      - Instead of checking level by level like BFS, DFS goes all the way
        down one branch to the target depth before backtracking.
      - At the target depth, we keep the first move that leads to the lowest
        total expected cost (highest expected chance of winning).
    """

    name = "dfs"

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

        # Step 2: run DFS using a stack of (depth, total_cost, first_move).
        stack: List[Tuple[int, float, Optional[str]]] = [(0, 0.0, None)]

        best_cost = float("inf")
        best_move: Optional[str] = None
        nodes_expanded = 0

        while stack:
            depth, total_cost, first_move = stack.pop()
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
                stack.append((depth + 1, next_cost, next_first))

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
    agent = DFSAgent(seed=42)
    sample_moves = ["rock", "paper", "scissors", "water", "fire"] * 4
    wins = draws = losses = 0
    total_nodes = 0
    total_time = 0.0

    print("=== DFS Agent Standalone Demo (20 rounds vs repeating cycle) ===")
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
