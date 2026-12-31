"""Random baseline AI agent for 5-move RPS."""

from __future__ import annotations

import random
import time
from typing import Dict, Optional

from .base import MOVES, BaseAgent


class RandomAgent(BaseAgent):
    """Picks a completely random move every round.

    Useful as a baseline: any smart AI should clearly beat this agent
    against players who have habits or patterns.
    """

    name = "random"

    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = random.Random(seed)

    def choose_move(self) -> Dict[str, object]:
        start = time.perf_counter()
        ai_move = self._rng.choice(MOVES)
        predicted = self._rng.choice(MOVES)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return {
            "ai_move": ai_move,
            "predicted_player_move": predicted,
            "execution_time_ms": round(elapsed_ms, 4),
            "nodes_expanded": 1,
        }

    def update(self, player_move: str, ai_move: str, result: str) -> None:
        # Random does not learn from past rounds.
        pass

    def reset(self) -> None:
        pass
