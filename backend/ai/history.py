"""Move history logger and player-move predictors (Random, Frequency, 1st-order Markov, N-gram, Adaptive)."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from .base import COUNTER_MOVE, MOVES, determine_result, validate_move

UNIFORM_DIST: dict[str, float] = {m: 1.0 / len(MOVES) for m in MOVES}


def _normalize_distribution(scores: dict[str, float]) -> dict[str, float]:
    """Normalize a move->score mapping into a valid probability distribution."""
    total = sum(max(0.0, scores.get(m, 0.0)) for m in MOVES)
    if total <= 0.0:
        return dict(UNIFORM_DIST)
    return {m: max(0.0, scores.get(m, 0.0)) / total for m in MOVES}


@dataclass(frozen=True)
class RoundRecord:
    """Single logged round of Rock-Paper-Scissors."""

    round_number: int
    player_move: str
    ai_move: str
    result: str


class MoveHistory:
    """Tracks round history, move frequencies, 3x3 Markov transitions, and N-gram patterns."""

    def __init__(self, max_ngram: int = 4) -> None:
        self.max_ngram = max_ngram
        self.records: list[RoundRecord] = []
        self.player_moves: list[str] = []
        self.ai_moves: list[str] = []
        self.counts: dict[str, int] = {m: 0 for m in MOVES}
        self.transition_matrix: dict[str, dict[str, int]] = {
            prev_m: {next_m: 0 for next_m in MOVES} for prev_m in MOVES
        }
        self.ngram_counts: dict[tuple[str, ...], dict[str, int]] = defaultdict(
            lambda: {m: 0 for m in MOVES}
        )
        self.result_counts: dict[str, int] = {"win": 0, "loss": 0, "draw": 0}

    def log(self, player_move: str, ai_move: str, result: str) -> RoundRecord:
        """Log a completed round and update frequency, Markov, and N-gram statistics."""
        p_move = validate_move(player_move)
        a_move = validate_move(ai_move)
        norm_result = result.strip().lower()
        if norm_result not in self.result_counts:
            norm_result = determine_result(p_move, a_move)

        # Update N-gram table using the sequence *before* appending current player move.
        history_len = len(self.player_moves)
        for n in range(1, min(self.max_ngram, history_len) + 1):
            ctx = tuple(self.player_moves[-n:])
            self.ngram_counts[ctx][p_move] += 1

        # Update 1st-order Markov 3x3 transition matrix.
        if self.player_moves:
            prev_move = self.player_moves[-1]
            self.transition_matrix[prev_move][p_move] += 1

        self.player_moves.append(p_move)
        self.ai_moves.append(a_move)
        self.counts[p_move] += 1
        self.result_counts[norm_result] += 1

        record = RoundRecord(
            round_number=len(self.records) + 1,
            player_move=p_move,
            ai_move=a_move,
            result=norm_result,
        )
        self.records.append(record)
        return record

    def reset(self) -> None:
        """Clear all recorded history and transition statistics."""
        self.records.clear()
        self.player_moves.clear()
        self.ai_moves.clear()
        self.counts = {m: 0 for m in MOVES}
        self.transition_matrix = {
            prev_m: {next_m: 0 for next_m in MOVES} for prev_m in MOVES
        }
        self.ngram_counts.clear()
        self.result_counts = {"win": 0, "loss": 0, "draw": 0}

    @property
    def total_rounds(self) -> int:
        return len(self.records)

    @property
    def last_player_move(self) -> str | None:
        return self.player_moves[-1] if self.player_moves else None

    def get_frequencies(self) -> dict[str, float]:
        """Return normalized empirical frequency of each player move."""
        return _normalize_distribution({m: float(self.counts[m]) for m in MOVES})

    def get_transition_probabilities(self) -> dict[str, dict[str, float]]:
        """Return the normalized 3x3 1st-order Markov transition matrix."""
        return {
            prev_m: _normalize_distribution(
                {next_m: float(self.transition_matrix[prev_m][next_m]) for next_m in MOVES}
            )
            for prev_m in MOVES
        }


class BasePredictor:
    """Base interface for player-move probability predictors."""

    name: str = "base"

    def predict_distribution(self, history: MoveHistory) -> dict[str, float]:
        raise NotImplementedError

    def predict_move(self, history: MoveHistory) -> str:
        dist = self.predict_distribution(history)
        max_prob = max(dist.values())
        best_moves = [m for m in MOVES if abs(dist[m] - max_prob) < 1e-12]
        return random.choice(best_moves) if len(best_moves) > 1 else best_moves[0]


class RandomPredictor(BasePredictor):
    """Uniform random baseline predictor."""

    name = "random"

    def __init__(self, rng: random.Random | None = None) -> None:
        self._rng = rng or random.Random()

    def predict_distribution(self, history: MoveHistory) -> dict[str, float]:
        return dict(UNIFORM_DIST)

    def predict_move(self, history: MoveHistory) -> str:
        return self._rng.choice(MOVES)


class FrequencyPredictor(BasePredictor):
    """Predicts the player's next move from overall move frequency with Laplace smoothing."""

    name = "frequency"

    def __init__(self, smoothing: float = 0.5) -> None:
        self.smoothing = smoothing

    def predict_distribution(self, history: MoveHistory) -> dict[str, float]:
        if history.total_rounds == 0:
            return dict(UNIFORM_DIST)
        smoothed = {m: history.counts[m] + self.smoothing for m in MOVES}
        return _normalize_distribution(smoothed)


class MarkovPredictor(BasePredictor):
    """1st-order Markov Chain predictor using the 3x3 player-move transition matrix."""

    name = "markov"

    def __init__(self, smoothing: float = 0.25) -> None:
        self.smoothing = smoothing

    def predict_distribution(self, history: MoveHistory) -> dict[str, float]:
        last_move = history.last_player_move
        if last_move is None:
            return dict(UNIFORM_DIST)
        row = history.transition_matrix[last_move]
        if sum(row.values()) == 0:
            return history.get_frequencies()
        smoothed = {m: row[m] + self.smoothing for m in MOVES}
        return _normalize_distribution(smoothed)


class NGramPredictor(BasePredictor):
    """Pattern recognition predictor using variable-order N-gram sequence matching."""

    name = "ngram"

    def __init__(self, max_n: int = 4, min_n: int = 2) -> None:
        self.max_n = max_n
        self.min_n = min_n

    def predict_distribution(self, history: MoveHistory) -> dict[str, float]:
        hist_len = len(history.player_moves)
        if hist_len < self.min_n:
            return dict(UNIFORM_DIST)

        blended = {m: 0.0 for m in MOVES}
        total_weight = 0.0

        for n in range(min(self.max_n, hist_len), self.min_n - 1, -1):
            ctx = tuple(history.player_moves[-n:])
            counts = history.ngram_counts.get(ctx)
            if not counts:
                continue
            obs = sum(counts.values())
            if obs == 0:
                continue
            # Longer exact matches receive exponentially higher weight.
            weight = float(n * n) * obs
            dist = _normalize_distribution({m: float(counts[m]) for m in MOVES})
            for m in MOVES:
                blended[m] += weight * dist[m]
            total_weight += weight

        if total_weight <= 0.0:
            return dict(UNIFORM_DIST)
        return _normalize_distribution(blended)


class AdaptiveEnsemblePredictor:
    """Combines predictors with adaptive weights boosted by recent round-win accuracy."""

    def __init__(
        self,
        learning_rate: float = 0.35,
        decay: float = 0.92,
        min_weight: float = 0.05,
        rng: random.Random | None = None,
    ) -> None:
        self.learning_rate = learning_rate
        self.decay = decay
        self.min_weight = min_weight
        self.predictors: dict[str, BasePredictor] = {
            "random": RandomPredictor(rng=rng),
            "frequency": FrequencyPredictor(),
            "markov": MarkovPredictor(),
            "ngram": NGramPredictor(),
        }
        self.initial_weights: dict[str, float] = {
            "random": 0.10,
            "frequency": 0.25,
            "markov": 0.35,
            "ngram": 0.30,
        }
        self.weights: dict[str, float] = dict(self.initial_weights)
        self.predictor_wins: dict[str, int] = {k: 0 for k in self.predictors}
        self.predictor_losses: dict[str, int] = {k: 0 for k in self.predictors}
        self._last_predictions: dict[str, str] = {}

    def prepare_predictions(self, history: MoveHistory) -> dict[str, str]:
        """Snapshot each predictor's move prediction before the player's move is revealed."""
        self._last_predictions = {
            name: pred.predict_move(history) for name, pred in self.predictors.items()
        }
        return dict(self._last_predictions)

    def predict_distribution(self, history: MoveHistory) -> dict[str, float]:
        """Return weighted probability distribution over the player's next move."""
        combined = {m: 0.0 for m in MOVES}
        for name, pred in self.predictors.items():
            dist = pred.predict_distribution(history)
            w = self.weights[name]
            for m in MOVES:
                combined[m] += w * dist[m]
        return _normalize_distribution(combined)

    def update_weights(self, actual_player_move: str, history: MoveHistory) -> None:
        """Boost predictors whose counter-move would beat actual_player_move."""
        p_move = validate_move(actual_player_move)
        if not self._last_predictions:
            self.prepare_predictions(history)

        updated: dict[str, float] = {}
        for name, predicted_player in self._last_predictions.items():
            counter_ai = COUNTER_MOVE[predicted_player]
            outcome = determine_result(p_move, counter_ai)

            w = self.weights[name] * self.decay
            if outcome == "win":
                self.predictor_wins[name] += 1
                w *= 1.0 + self.learning_rate
            elif outcome == "loss":
                self.predictor_losses[name] += 1
                w *= max(0.25, 1.0 - self.learning_rate * 0.75)
            # Draw leaves decayed weight neutral.
            updated[name] = max(self.min_weight, w)

        total = sum(updated.values())
        self.weights = {name: val / total for name, val in updated.items()}
        self._last_predictions.clear()

    def reset(self) -> None:
        """Reset adaptive weights and predictor win/loss counters."""
        self.weights = dict(self.initial_weights)
        self.predictor_wins = {k: 0 for k in self.predictors}
        self.predictor_losses = {k: 0 for k in self.predictors}
        self._last_predictions.clear()

    def get_summary(self) -> dict[str, Any]:
        """Return current weights and per-predictor performance metrics."""
        return {
            "weights": {k: round(v, 4) for k, v in self.weights.items()},
            "wins": dict(self.predictor_wins),
            "losses": dict(self.predictor_losses),
            "dominant_predictor": max(self.weights, key=self.weights.get),
        }
