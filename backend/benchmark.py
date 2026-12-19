"""Automated benchmark comparing BFS vs. DFS vs. A* across simulated player habits."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ai.astar_agent import AStarAgent  # noqa: E402
from ai.base import COUNTER_MOVE, LOSING_MOVE, MOVES, BaseAgent, determine_result  # noqa: E402
from ai.history import MarkovPredictor, MoveHistory  # noqa: E402

try:
    from ai.bfs_agent import BFSAgent  # type: ignore  # noqa: E402
except ImportError:
    BFSAgent = None  # type: ignore

try:
    from ai.dfs_agent import DFSAgent  # type: ignore  # noqa: E402
except ImportError:
    DFSAgent = None  # type: ignore


class _ReferenceBFSAgent(BaseAgent):
    """Fallback BFS agent used when teammate's ai/bfs_agent.py is not yet present."""

    name = "bfs"

    def __init__(self, lookahead_depth: int = 3, rng: random.Random | None = None) -> None:
        self.lookahead_depth = lookahead_depth
        self.history = MoveHistory()
        self.predictor = MarkovPredictor()
        self._rng = rng or random.Random()

    def choose_move(self) -> dict[str, Any]:
        start = time.perf_counter()
        dist = self.predictor.predict_distribution(self.history)
        predicted = max(MOVES, key=lambda m: dist[m])

        queue: deque[tuple[int, float, str | None]] = deque([(0, 0.0, None)])
        best_cost = float("inf")
        best_move = COUNTER_MOVE[predicted]
        nodes_expanded = 0

        while queue:
            depth, cost, first_move = queue.popleft()
            nodes_expanded += 1
            if depth >= self.lookahead_depth:
                if cost < best_cost and first_move is not None:
                    best_cost = cost
                    best_move = first_move
                continue
            for move in MOVES:
                step_cost = 1.0 - (dist[LOSING_MOVE[move]] + 0.5 * dist[move])
                queue.append((depth + 1, cost + step_cost, first_move or move))

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return {
            "ai_move": best_move,
            "predicted_player_move": predicted,
            "execution_time_ms": round(elapsed_ms, 4),
            "nodes_expanded": nodes_expanded,
        }

    def update(self, player_move: str, ai_move: str, result: str) -> None:
        self.history.log(player_move, ai_move, result)

    def reset(self) -> None:
        self.history.reset()


class _ReferenceDFSAgent(BaseAgent):
    """Fallback DFS agent used when teammate's ai/dfs_agent.py is not yet present."""

    name = "dfs"

    def __init__(self, lookahead_depth: int = 3, rng: random.Random | None = None) -> None:
        self.lookahead_depth = lookahead_depth
        self.history = MoveHistory()
        self.predictor = MarkovPredictor()
        self._rng = rng or random.Random()

    def choose_move(self) -> dict[str, Any]:
        start = time.perf_counter()
        dist = self.predictor.predict_distribution(self.history)
        predicted = max(MOVES, key=lambda m: dist[m])

        stack: list[tuple[int, float, str | None]] = [(0, 0.0, None)]
        best_cost = float("inf")
        best_move = COUNTER_MOVE[predicted]
        nodes_expanded = 0

        while stack:
            depth, cost, first_move = stack.pop()
            nodes_expanded += 1
            if depth >= self.lookahead_depth:
                if cost < best_cost and first_move is not None:
                    best_cost = cost
                    best_move = first_move
                continue
            for move in MOVES:
                step_cost = 1.0 - (dist[LOSING_MOVE[move]] + 0.5 * dist[move])
                stack.append((depth + 1, cost + step_cost, first_move or move))

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return {
            "ai_move": best_move,
            "predicted_player_move": predicted,
            "execution_time_ms": round(elapsed_ms, 4),
            "nodes_expanded": nodes_expanded,
        }

    def update(self, player_move: str, ai_move: str, result: str) -> None:
        self.history.log(player_move, ai_move, result)

    def reset(self) -> None:
        self.history.reset()


# --- Simulated Player Habits ---

class SimulatedPlayer:
    """Base simulated player for benchmarking AI agents."""

    def next_move(self, round_idx: int, last_player_move: str | None, last_ai_result: str | None) -> str:
        raise NotImplementedError


class BiasedPlayer(SimulatedPlayer):
    """Plays 'rock' 70% of the time, 'paper' 15%, 'scissors' 15%."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng

    def next_move(self, round_idx: int, last_player_move: str | None, last_ai_result: str | None) -> str:
        return self.rng.choices(MOVES, weights=[0.70, 0.15, 0.15], k=1)[0]


class CyclicPlayer(SimulatedPlayer):
    """Cycles deterministically: rock -> paper -> scissors -> rock."""

    def next_move(self, round_idx: int, last_player_move: str | None, last_ai_result: str | None) -> str:
        return MOVES[round_idx % len(MOVES)]


class WinStayLoseShiftPlayer(SimulatedPlayer):
    """Repeats move if player won last round; shifts cyclically if player lost or drew."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng

    def next_move(self, round_idx: int, last_player_move: str | None, last_ai_result: str | None) -> str:
        if last_player_move is None:
            return self.rng.choice(MOVES)
        # last_ai_result == 'loss' means player won.
        if last_ai_result == "loss":
            return last_player_move
        idx = MOVES.index(last_player_move)
        return MOVES[(idx + 1) % len(MOVES)]


class StrategySwitchPlayer(SimulatedPlayer):
    """Switches habit every third of the match: biased -> cyclic -> win-stay/lose-shift."""

    def __init__(self, total_rounds: int, rng: random.Random) -> None:
        self.total_rounds = total_rounds
        self.biased = BiasedPlayer(rng)
        self.cyclic = CyclicPlayer()
        self.wsls = WinStayLoseShiftPlayer(rng)

    def next_move(self, round_idx: int, last_player_move: str | None, last_ai_result: str | None) -> str:
        phase_len = max(1, self.total_rounds // 3)
        if round_idx < phase_len:
            return self.biased.next_move(round_idx, last_player_move, last_ai_result)
        if round_idx < 2 * phase_len:
            return self.cyclic.next_move(round_idx, last_player_move, last_ai_result)
        return self.wsls.next_move(round_idx, last_player_move, last_ai_result)


@dataclass
class BenchmarkResult:
    habit: str
    algorithm: str
    rounds: int
    ai_wins: int
    player_wins: int
    draws: int
    ai_win_rate: float
    late_game_win_rate: float
    avg_execution_time_ms: float
    avg_nodes_expanded: float
    convergence_round: int | None


def _compute_convergence_round(outcomes: list[int], window: int = 20, threshold: float = 0.55) -> int | None:
    """Return 1-indexed round where rolling AI win rate first reaches threshold."""
    if len(outcomes) < window:
        return None
    for idx in range(window, len(outcomes) + 1):
        win_rate = sum(outcomes[idx - window : idx]) / window
        if win_rate >= threshold:
            return idx
    return None


def evaluate_agent(
    agent: BaseAgent,
    algo_label: str,
    habit_name: str,
    player_factory: Callable[[], SimulatedPlayer],
    rounds: int,
) -> BenchmarkResult:
    """Run a single agent against a simulated player for `rounds` rounds."""
    agent.reset()
    player = player_factory()

    ai_wins = 0
    player_wins = 0
    draws = 0
    total_time_ms = 0.0
    total_nodes = 0
    win_indicators: list[int] = []

    last_player_move: str | None = None
    last_ai_result: str | None = None

    for r in range(rounds):
        decision = agent.choose_move()
        ai_move = decision["ai_move"]
        total_time_ms += float(decision["execution_time_ms"])
        total_nodes += int(decision["nodes_expanded"])

        player_move = player.next_move(r, last_player_move, last_ai_result)
        result = determine_result(player_move, ai_move)

        if result == "win":
            ai_wins += 1
            win_indicators.append(1)
        elif result == "loss":
            player_wins += 1
            win_indicators.append(0)
        else:
            draws += 1
            win_indicators.append(0)

        agent.update(player_move, ai_move, result)
        last_player_move = player_move
        last_ai_result = result

    late_start = int(rounds * 0.7)
    late_slice = win_indicators[late_start:]
    late_win_rate = (sum(late_slice) / len(late_slice)) if late_slice else 0.0

    return BenchmarkResult(
        habit=habit_name,
        algorithm=algo_label,
        rounds=rounds,
        ai_wins=ai_wins,
        player_wins=player_wins,
        draws=draws,
        ai_win_rate=round(ai_wins / rounds, 4),
        late_game_win_rate=round(late_win_rate, 4),
        avg_execution_time_ms=round(total_time_ms / rounds, 4),
        avg_nodes_expanded=round(total_nodes / rounds, 2),
        convergence_round=_compute_convergence_round(win_indicators),
    )


def run_benchmarks(rounds: int = 150, seed: int = 42) -> list[BenchmarkResult]:
    """Run BFS vs. DFS vs. A* across all four simulated player habits."""
    habits: list[tuple[str, Callable[[random.Random], SimulatedPlayer]]] = [
        ("biased", lambda rng: BiasedPlayer(rng)),
        ("cyclic", lambda rng: CyclicPlayer()),
        ("win-stay/lose-shift", lambda rng: WinStayLoseShiftPlayer(rng)),
        ("strategy-switch", lambda rng: StrategySwitchPlayer(rounds, rng)),
    ]

    results: list[BenchmarkResult] = []
    for habit_idx, (habit_name, make_player) in enumerate(habits):
        agent_specs: list[tuple[str, Callable[[random.Random], BaseAgent]]] = [
            (
                "bfs" if BFSAgent is not None else "bfs (ref)",
                lambda rng: BFSAgent() if BFSAgent is not None else _ReferenceBFSAgent(rng=rng),
            ),
            (
                "dfs" if DFSAgent is not None else "dfs (ref)",
                lambda rng: DFSAgent() if DFSAgent is not None else _ReferenceDFSAgent(rng=rng),
            ),
            ("astar", lambda rng: AStarAgent(rng=rng)),
        ]

        for algo_idx, (algo_label, make_agent) in enumerate(agent_specs):
            # Give each habit the same player RNG seed so comparisons are fair.
            player_rng = random.Random(seed + habit_idx)
            agent_rng = random.Random(seed + 1000 + habit_idx * 10 + algo_idx)
            res = evaluate_agent(
                agent=make_agent(agent_rng),
                algo_label=algo_label,
                habit_name=habit_name,
                player_factory=lambda pr=player_rng, mp=make_player: mp(pr),
                rounds=rounds,
            )
            results.append(res)

    return results


def _print_table(results: list[BenchmarkResult]) -> None:
    header = (
        f"{'Habit':<21} | {'Algo':<10} | {'WinRate':>7} | {'LateWin':>7} | "
        f"{'AvgMs':>8} | {'AvgNodes':>8} | {'ConvRnd':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        conv = str(r.convergence_round) if r.convergence_round is not None else "-"
        print(
            f"{r.habit:<21} | {r.algorithm:<10} | {r.ai_win_rate * 100:6.1f}% | "
            f"{r.late_game_win_rate * 100:6.1f}% | {r.avg_execution_time_ms:8.4f} | "
            f"{r.avg_nodes_expanded:8.2f} | {conv:>7}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark BFS vs. DFS vs. A* RPS agents.")
    parser.add_argument("--rounds", type=int, default=150, help="Rounds per matchup (default: 150)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--json", action="store_true", help="Output results as JSON")
    args = parser.parse_args()

    results = run_benchmarks(rounds=args.rounds, seed=args.seed)
    if args.json:
        print(json.dumps([asdict(r) for r in results], indent=2))
    else:
        _print_table(results)


if __name__ == "__main__":
    main()
