"""Compare Random, BFS, DFS, and A* on 5-move Rock-Paper-Scissors.

Run directly:
    python3 backend/benchmark.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Dict, List, Type

# Make sure backend/ is on sys.path no matter where this script is run from.
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ai import AStarAgent, BaseAgent, BFSAgent, DFSAgent, MOVES, RandomAgent, get_result


def make_biased_moves(rounds: int, seed: int) -> List[str]:
    """Plays 'fire' 70% of the time and other moves 30% of the time."""
    rng = random.Random(seed)
    others = [m for m in MOVES if m != "fire"]
    return ["fire" if rng.random() < 0.70 else rng.choice(others) for _ in range(rounds)]


def make_cycle_moves(rounds: int) -> List[str]:
    """Repeats the 5-move cycle: rock -> paper -> scissors -> water -> fire."""
    return [MOVES[i % len(MOVES)] for i in range(rounds)]


def make_transition_moves(rounds: int) -> List[str]:
    """Always follows a fixed next-move rule."""
    next_map = {
        "rock": "water",
        "water": "paper",
        "paper": "fire",
        "fire": "scissors",
        "scissors": "rock",
    }
    moves = ["rock"]
    for _ in range(rounds - 1):
        moves.append(next_map[moves[-1]])
    return moves


def make_switcher_moves(rounds: int) -> List[str]:
    """Plays 'rock' for the first half, then switches to a cycle for the second half."""
    half = rounds // 2
    first_half = ["rock"] * half
    second_half = [MOVES[i % len(MOVES)] for i in range(rounds - half)]
    return first_half + second_half


def make_random_moves(rounds: int, seed: int) -> List[str]:
    """Purely random moves (no algorithm should beat ~40% win rate here)."""
    rng = random.Random(seed)
    return [rng.choice(MOVES) for _ in range(rounds)]


def evaluate_agent(
    agent_cls: Type[BaseAgent],
    player_moves: List[str],
    seed: int = 42,
) -> Dict[str, float]:
    """Play one full match and return win/draw/loss rates, nodes, and timing."""
    agent = agent_cls(seed=seed)
    wins = draws = losses = 0
    total_nodes = 0
    total_time_ms = 0.0

    for player_move in player_moves:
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
        total_time_ms += float(decision["execution_time_ms"])

    n = len(player_moves)
    return {
        "win_pct": 100.0 * wins / n,
        "draw_pct": 100.0 * draws / n,
        "loss_pct": 100.0 * losses / n,
        "avg_nodes": total_nodes / n,
        "avg_time_ms": total_time_ms / n,
    }


def main() -> None:
    rounds = 200
    seed = 42

    agents: List[Type[BaseAgent]] = [RandomAgent, BFSAgent, DFSAgent, AStarAgent]
    scenarios: Dict[str, List[str]] = {
        "Biased (70% fire)": make_biased_moves(rounds, seed),
        "5-Move Cycle": make_cycle_moves(rounds),
        "Transition Habit": make_transition_moves(rounds),
        "Strategy Switcher": make_switcher_moves(rounds),
        "Pure Random": make_random_moves(rounds, seed),
    }

    print(f"5-Move RPS Algorithm Comparison ({rounds} rounds per scenario)")
    print("=" * 74)

    overall: Dict[str, List[Dict[str, float]]] = {cls.name: [] for cls in agents}

    for scenario_name, moves in scenarios.items():
        print(f"\nScenario: {scenario_name}")
        print(f"{'Algorithm':<10} | {'Win %':>7} | {'Draw %':>7} | {'Loss %':>7} | {'Avg Nodes':>10} | {'Avg Time (ms)':>13}")
        print("-" * 74)
        for cls in agents:
            stats = evaluate_agent(cls, moves, seed=seed)
            overall[cls.name].append(stats)
            print(
                f"{cls.name.upper():<10} | "
                f"{stats['win_pct']:>6.1f}% | "
                f"{stats['draw_pct']:>6.1f}% | "
                f"{stats['loss_pct']:>6.1f}% | "
                f"{stats['avg_nodes']:>10.1f} | "
                f"{stats['avg_time_ms']:>13.4f}"
            )

    print("\n" + "=" * 74)
    print("Overall Average (all scenarios)")
    print(f"{'Algorithm':<10} | {'Win %':>7} | {'Draw %':>7} | {'Loss %':>7} | {'Avg Nodes':>10} | {'Avg Time (ms)':>13}")
    print("-" * 74)
    for cls in agents:
        rows = overall[cls.name]
        avg = {
            key: sum(r[key] for r in rows) / len(rows)
            for key in ("win_pct", "draw_pct", "loss_pct", "avg_nodes", "avg_time_ms")
        }
        print(
            f"{cls.name.upper():<10} | "
            f"{avg['win_pct']:>6.1f}% | "
            f"{avg['draw_pct']:>6.1f}% | "
            f"{avg['loss_pct']:>6.1f}% | "
            f"{avg['avg_nodes']:>10.1f} | "
            f"{avg['avg_time_ms']:>13.4f}"
        )


if __name__ == "__main__":
    main()
