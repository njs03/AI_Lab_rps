"""Shared base interface and game utilities for RPS search agents (A*, BFS, DFS)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

MOVES: tuple[str, ...] = ("rock", "paper", "scissors")

# Mapping from a move to the move that beats it.
COUNTER_MOVE: dict[str, str] = {
    "rock": "paper",
    "paper": "scissors",
    "scissors": "rock",
}

# Mapping from a move to the move it beats.
LOSING_MOVE: dict[str, str] = {
    "rock": "scissors",
    "paper": "rock",
    "scissors": "paper",
}


def validate_move(move: str) -> str:
    """Normalize and validate an RPS move string."""
    normalized = move.strip().lower()
    if normalized not in MOVES:
        raise ValueError(f"Invalid move '{move}'. Expected one of {MOVES}.")
    return normalized


def determine_result(player_move: str, ai_move: str) -> str:
    """Return the round outcome from the AI's perspective: 'win', 'loss', or 'draw'."""
    p_move = validate_move(player_move)
    a_move = validate_move(ai_move)
    if p_move == a_move:
        return "draw"
    if COUNTER_MOVE[p_move] == a_move:
        return "win"
    return "loss"


class BaseAgent(ABC):
    """Abstract base class that A*, BFS, and DFS agents must all implement."""

    name: str = "base"

    @abstractmethod
    def update(self, player_move: str, ai_move: str, result: str) -> None:
        """Record a completed round and update internal state/history."""

    @abstractmethod
    def choose_move(self) -> dict[str, Any]:
        """Select the next AI move.

        Returns:
            dict with keys:
                - ai_move (str): 'rock' | 'paper' | 'scissors'
                - predicted_player_move (str): 'rock' | 'paper' | 'scissors'
                - execution_time_ms (float): decision latency in milliseconds
                - nodes_expanded (int): search nodes expanded during selection
        """

    def reset(self) -> None:
        """Reset agent state for a new game session."""
        return None
