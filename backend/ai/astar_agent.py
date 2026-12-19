"""A* Search AI Agent for Rock-Paper-Scissors using Markov/Ensemble heuristic."""

from __future__ import annotations

import heapq
import random
import time
from dataclasses import dataclass, field
from typing import Any

from .base import COUNTER_MOVE, LOSING_MOVE, MOVES, BaseAgent, validate_move
from .history import AdaptiveEnsemblePredictor, MoveHistory


@dataclass(order=True)
class _SearchNode:
    """Priority-queue node for A* lookahead search."""

    f_score: float
    tie_breaker: float
    depth: int = field(compare=False)
    g_score: float = field(compare=False)
    h_score: float = field(compare=False)
    first_ai_move: str | None = field(compare=False)


class AStarAgent(BaseAgent):
    """A* Search agent minimizing f(n) = g(n) + h(n) over a multi-round lookahead tree."""

    name = "astar"

    def __init__(
        self,
        lookahead_depth: int = 3,
        history: MoveHistory | None = None,
        ensemble: AdaptiveEnsemblePredictor | None = None,
        rng: random.Random | None = None,
    ) -> None:
        if lookahead_depth < 1:
            raise ValueError("lookahead_depth must be at least 1.")
        self.lookahead_depth = lookahead_depth
        self.history = history if history is not None else MoveHistory()
        self._rng = rng or random.Random()
        self.ensemble = (
            ensemble if ensemble is not None else AdaptiveEnsemblePredictor(rng=self._rng)
        )

    def _propagate_distribution(
        self,
        dist: dict[str, float],
        transition_probs: dict[str, dict[str, float]],
    ) -> dict[str, float]:
        """Propagate player-move probabilities one step forward via the 3x3 Markov matrix."""
        next_dist = {m: 0.0 for m in MOVES}
        for prev_m, prev_p in dist.items():
            row = transition_probs[prev_m]
            for next_m in MOVES:
                next_dist[next_m] += prev_p * row[next_m]
        return next_dist

    @staticmethod
    def _expected_step_cost(ai_move: str, player_dist: dict[str, float]) -> float:
        """Expected regret cost in [0, 1]: 0 = certain win, 0.5 = draw, 1 = certain loss."""
        win_prob = player_dist[LOSING_MOVE[ai_move]]
        draw_prob = player_dist[ai_move]
        return 1.0 - (win_prob + 0.5 * draw_prob)

    def _build_depth_distributions(
        self, initial_dist: dict[str, float]
    ) -> list[dict[str, float]]:
        """Precompute player-move probability distributions for depths 0..D-1."""
        transition_probs = self.history.get_transition_probabilities()
        dists = [initial_dist]
        for _ in range(1, self.lookahead_depth):
            dists.append(self._propagate_distribution(dists[-1], transition_probs))
        return dists

    def choose_move(self) -> dict[str, Any]:
        """Run A* search (f(n) = g(n) + h(n)) to pick the optimal counter-move."""
        start_time = time.perf_counter()

        # Snapshot individual predictor guesses for adaptive weighting on update().
        self.ensemble.prepare_predictions(self.history)
        initial_dist = self.ensemble.predict_distribution(self.history)
        predicted_player_move = max(MOVES, key=lambda m: initial_dist[m])

        depth_dists = self._build_depth_distributions(initial_dist)

        # Admissible lower-bound cost per depth: min expected step cost at each future round.
        min_step_costs = [
            min(self._expected_step_cost(m, d_dist) for m in MOVES)
            for d_dist in depth_dists
        ]
        suffix_min_heuristic = [0.0] * (self.lookahead_depth + 1)
        for d in range(self.lookahead_depth - 1, -1, -1):
            suffix_min_heuristic[d] = suffix_min_heuristic[d + 1] + min_step_costs[d]

        root_h = suffix_min_heuristic[0]
        open_heap: list[_SearchNode] = [
            _SearchNode(
                f_score=root_h,
                tie_breaker=0.0,
                depth=0,
                g_score=0.0,
                h_score=root_h,
                first_ai_move=None,
            )
        ]

        nodes_expanded = 0
        chosen_move: str | None = None

        while open_heap:
            current = heapq.heappop(open_heap)
            nodes_expanded += 1

            if current.depth >= self.lookahead_depth:
                chosen_move = current.first_ai_move
                break

            d_dist = depth_dists[current.depth]
            next_depth = current.depth + 1
            next_h = suffix_min_heuristic[next_depth]

            # Shuffle move order slightly for unbiased tie-breaking when probabilities are equal.
            candidate_moves = list(MOVES)
            self._rng.shuffle(candidate_moves)

            for move in candidate_moves:
                step_cost = self._expected_step_cost(move, d_dist)
                next_g = current.g_score + step_cost
                next_f = next_g + next_h
                first_move = move if current.first_ai_move is None else current.first_ai_move

                heapq.heappush(
                    open_heap,
                    _SearchNode(
                        f_score=next_f,
                        tie_breaker=self._rng.random(),
                        depth=next_depth,
                        g_score=next_g,
                        h_score=next_h,
                        first_ai_move=first_move,
                    ),
                )

        if chosen_move is None:
            chosen_move = COUNTER_MOVE[predicted_player_move]

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return {
            "ai_move": chosen_move,
            "predicted_player_move": predicted_player_move,
            "execution_time_ms": round(elapsed_ms, 4),
            "nodes_expanded": nodes_expanded,
        }

    def update(self, player_move: str, ai_move: str, result: str) -> None:
        """Update move history, Markov/N-gram tables, and adaptive predictor weights."""
        p_move = validate_move(player_move)
        a_move = validate_move(ai_move)
        self.ensemble.update_weights(p_move, self.history)
        self.history.log(p_move, a_move, result)

    def reset(self) -> None:
        """Reset move history and adaptive predictor weights."""
        self.history.reset()
        self.ensemble.reset()
