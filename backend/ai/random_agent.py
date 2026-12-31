"""Random baseline AI agent for 5-move RPS."""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path
from typing import Dict, Optional

# Allow running this file directly: python backend/ai/random_agent.py
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from ai.base import MOVES, BaseAgent, get_result
else:
    from .base import MOVES, BaseAgent, get_result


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


def _demo() -> None:
    agent = RandomAgent(seed=42)
    sample_moves = ["rock", "paper", "scissors", "water", "fire"] * 4
    wins = draws = losses = 0
    total_nodes = 0
    total_time = 0.0

    print("=== Random Agent Standalone Demo (20 rounds vs repeating cycle) ===")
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
