"""Shared helpers and base class for all 5-move RPS AI agents."""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List

# Make sure we can import backend/rules.py regardless of where Python is run from.
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rules import BEATS, MOVES, get_result  # noqa: E402


def expected_step_cost(ai_move: str, player_probs: Dict[str, float]) -> float:
    """How risky an AI move is against the player's predicted move probabilities.

    Returns a number from 0.0 to 1.0:
      - 0.0 means guaranteed win
      - 0.5 means draw
      - 1.0 means guaranteed loss
    """
    win_prob = sum(player_probs[m] for m in BEATS[ai_move])
    draw_prob = player_probs[ai_move]
    return 1.0 - (win_prob + 0.5 * draw_prob)


def best_direct_counter(player_probs: Dict[str, float]) -> str:
    """Pick the single move with the lowest expected cost right now."""
    return min(MOVES, key=lambda move: expected_step_cost(move, player_probs))


def propagate_probs(
    current_probs: Dict[str, float],
    transition_probs: Dict[str, Dict[str, float]],
) -> Dict[str, float]:
    """Estimate the player's move probabilities one round further into the future.

    Uses the Markov rule:
        P(next move = j) = sum over i of P(current move = i) * P(j | i)
    """
    next_probs = {move: 0.0 for move in MOVES}
    for prev_move, prev_prob in current_probs.items():
        for next_move in MOVES:
            next_probs[next_move] += prev_prob * transition_probs[prev_move][next_move]
    return next_probs


def build_future_probs(
    initial_probs: Dict[str, float],
    transition_probs: Dict[str, Dict[str, float]],
    depth: int,
) -> List[Dict[str, float]]:
    """Build one predicted probability dictionary for each lookahead round."""
    future = [initial_probs]
    for _ in range(1, depth):
        future.append(propagate_probs(future[-1], transition_probs))
    return future


class BaseAgent(ABC):
    """Common interface so every algorithm can be played and compared the same way."""

    name: str = "base"

    @abstractmethod
    def choose_move(self) -> Dict[str, object]:
        """Choose the AI's next move before seeing the player's current move.

        Should return a dict with:
          - ai_move: str
          - predicted_player_move: str
          - execution_time_ms: float
          - nodes_expanded: int
        """

    @abstractmethod
    def update(self, player_move: str, ai_move: str, result: str) -> None:
        """Learn from the completed round."""

    @abstractmethod
    def reset(self) -> None:
        """Forget previous rounds and start fresh."""


__all__ = [
    "BEATS",
    "MOVES",
    "get_result",
    "BaseAgent",
    "expected_step_cost",
    "best_direct_counter",
    "propagate_probs",
    "build_future_probs",
]
