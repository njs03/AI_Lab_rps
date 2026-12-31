"""Simple move history tracker and player-move predictor for 5-move RPS.

All search agents (BFS, DFS, A*) share this same predictor so that comparing
them only measures differences in how each search algorithm chooses moves.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

from .base import MOVES


class MovePredictor:
    """Tracks the player's past moves and guesses what they might play next.

    It blends three easy-to-understand ideas:
      1. Frequency: which moves the player picks most often overall.
      2. Markov chain (1-step): after playing move A, what they usually play next.
      3. Short patterns (2-step & 3-step): repeating sequences like rock -> fire -> water.
    """

    def __init__(self, smoothing: float = 0.5) -> None:
        self.smoothing = smoothing
        self.player_history: List[str] = []
        self.counts: Dict[str, int] = {m: 0 for m in MOVES}
        self.transitions: Dict[str, Dict[str, int]] = {
            prev_m: {next_m: 0 for next_m in MOVES} for prev_m in MOVES
        }
        self.patterns: Dict[Tuple[str, ...], Dict[str, int]] = defaultdict(
            lambda: {m: 0 for m in MOVES}
        )

    def reset(self) -> None:
        self.player_history.clear()
        self.counts = {m: 0 for m in MOVES}
        self.transitions = {
            prev_m: {next_m: 0 for next_m in MOVES} for prev_m in MOVES
        }
        self.patterns.clear()

    def record(self, player_move: str) -> None:
        """Save the player's latest move and update frequency, Markov, and pattern tables."""
        # Update 1-step Markov transition from the previous move.
        if self.player_history:
            prev_move = self.player_history[-1]
            self.transitions[prev_move][player_move] += 1

        # Update 2-move and 3-move sequence patterns.
        for length in (2, 3):
            if len(self.player_history) >= length:
                key = tuple(self.player_history[-length:])
                self.patterns[key][player_move] += 1

        self.player_history.append(player_move)
        self.counts[player_move] += 1

    def get_frequency_probs(self) -> Dict[str, float]:
        """Probability of each move based on how often it was played so far."""
        total = sum(self.counts.values()) + self.smoothing * len(MOVES)
        return {
            m: (self.counts[m] + self.smoothing) / total for m in MOVES
        }

    def get_transition_probs(self) -> Dict[str, Dict[str, float]]:
        """5x5 Markov transition table: P(next_move | previous_move)."""
        probs: Dict[str, Dict[str, float]] = {}
        freq_fallback = self.get_frequency_probs()

        for prev_m in MOVES:
            row = self.transitions[prev_m]
            row_total = sum(row.values())
            if row_total == 0:
                probs[prev_m] = dict(freq_fallback)
            else:
                denom = row_total + self.smoothing * len(MOVES)
                probs[prev_m] = {
                    next_m: (row[next_m] + self.smoothing) / denom for next_m in MOVES
                }
        return probs

    def _get_markov_next(self) -> Dict[str, float]:
        if not self.player_history:
            return {m: 1.0 / len(MOVES) for m in MOVES}
        last_move = self.player_history[-1]
        return self.get_transition_probs()[last_move]

    def _get_pattern_next(self) -> Dict[str, float] | None:
        """Return probabilities from the longest matching recent pattern (length 3 or 2)."""
        for length in (3, 2):
            if len(self.player_history) >= length:
                key = tuple(self.player_history[-length:])
                if key in self.patterns:
                    row = self.patterns[key]
                    total = sum(row.values())
                    if total > 0:
                        denom = total + 0.25 * len(MOVES)
                        return {m: (row[m] + 0.25) / denom for m in MOVES}
        return None

    def predict_next_probs(self) -> Dict[str, float]:
        """Blend frequency, Markov, and pattern guesses into one probability dict."""
        if not self.player_history:
            return {m: 1.0 / len(MOVES) for m in MOVES}

        freq = self.get_frequency_probs()
        markov = self._get_markov_next()
        pattern = self._get_pattern_next()

        if pattern is not None:
            # Give highest weight to exact recent sequence matches when we have them.
            blended = {
                m: 0.20 * freq[m] + 0.35 * markov[m] + 0.45 * pattern[m]
                for m in MOVES
            }
        else:
            blended = {
                m: 0.35 * freq[m] + 0.65 * markov[m]
                for m in MOVES
            }

        total = sum(blended.values())
        return {m: blended[m] / total for m in MOVES}

    def most_likely_move(self) -> str:
        probs = self.predict_next_probs()
        return max(MOVES, key=lambda m: probs[m])
