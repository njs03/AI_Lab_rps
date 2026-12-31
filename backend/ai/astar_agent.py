"""A* Search AI agent for 5-move RPS."""

from __future__ import annotations

import heapq
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Allow running this file directly: python backend/ai/astar_agent.py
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


class AStarAgent(BaseAgent):
    """Finds the best move using A* Search: f(n) = g(n) + h(n).

    How A* works here:
      - g(n): total expected cost of the moves picked so far (rounds 0..depth-1).
      - h(n): optimistic lower bound on the remaining rounds (sum of the lowest
              possible step cost at each future round). Because h(n) never
              overestimates, it is admissible.
      - f(n) = g(n) + h(n): priority score in our min-heap (heapq).
      - A* always pops the node with the lowest f(n), so the first time it
        reaches `lookahead_depth`, that path is guaranteed optimal — usually
        expanding far fewer nodes than BFS or DFS.
    """

    name = "astar"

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

        # Step 1: predict player move probabilities for each future round.
        initial_probs = self.predictor.predict_next_probs()
        predicted_move = max(MOVES, key=lambda m: initial_probs[m])
        future_probs = build_future_probs(
            initial_probs,
            self.predictor.get_transition_probs(),
            self.lookahead_depth,
        )

        # Step 2: precompute the admissible heuristic h(n) for each depth.
        min_cost_per_round = [
            min(expected_step_cost(move, round_probs) for move in MOVES)
            for round_probs in future_probs
        ]
        remaining_min_cost = [0.0] * (self.lookahead_depth + 1)
        for depth in range(self.lookahead_depth - 1, -1, -1):
            remaining_min_cost[depth] = (
                remaining_min_cost[depth + 1] + min_cost_per_round[depth]
            )

        # Step 3: run A* using a min-heap of (f, tie_breaker, depth, g, first_move).
        root_h = remaining_min_cost[0]
        open_heap: List[Tuple[float, float, int, float, Optional[str]]] = [
            (root_h, 0.0, 0, 0.0, None)
        ]

        best_move: Optional[str] = None
        nodes_expanded = 0

        while open_heap:
            _, _, depth, g_cost, first_move = heapq.heappop(open_heap)
            nodes_expanded += 1

            # With an admissible heuristic, the first goal node popped is optimal.
            if depth == self.lookahead_depth:
                best_move = first_move
                break

            round_probs = future_probs[depth]
            next_depth = depth + 1
            next_h = remaining_min_cost[next_depth]

            candidate_moves = list(MOVES)
            self._rng.shuffle(candidate_moves)

            for move in candidate_moves:
                next_g = g_cost + expected_step_cost(move, round_probs)
                next_f = next_g + next_h
                next_first = move if first_move is None else first_move

                heapq.heappush(
                    open_heap,
                    (next_f, self._rng.random(), next_depth, next_g, next_first),
                )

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
    agent = AStarAgent(seed=42)
    sample_moves = ["rock", "paper", "scissors", "water", "fire"] * 4
    wins = draws = losses = 0
    total_nodes = 0
    total_time = 0.0

    print("=== A* Agent Standalone Demo (20 rounds vs repeating cycle) ===")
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
