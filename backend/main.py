"""FastAPI backend server for the AI Rock-Paper-Scissors Arena."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ai.astar_agent import AStarAgent  # noqa: E402
from ai.base import BaseAgent, determine_result, validate_move  # noqa: E402

# Optional teammate agents (auto-registered once merged).
try:
    from ai.bfs_agent import BFSAgent  # type: ignore  # noqa: E402
except ImportError:
    BFSAgent = None  # type: ignore

try:
    from ai.dfs_agent import DFSAgent  # type: ignore  # noqa: E402
except ImportError:
    DFSAgent = None  # type: ignore


class PlayRoundRequest(BaseModel):
    player_move: str = Field(..., description="Player move: rock, paper, or scissors")
    algorithm: str = Field(
        default="astar",
        description="Search algorithm to use: astar, bfs, or dfs",
    )


class PlayRoundResponse(BaseModel):
    round_number: int
    algorithm: str
    player_move: str
    ai_move: str
    predicted_player_move: str
    result: Literal["win", "loss", "draw"]
    winner: Literal["ai", "player", "draw"]
    execution_time_ms: float
    nodes_expanded: int
    score: dict[str, int]


class ResetResponse(BaseModel):
    status: str
    message: str


def _create_agents() -> dict[str, BaseAgent]:
    agents: dict[str, BaseAgent] = {"astar": AStarAgent()}
    if BFSAgent is not None:
        agents["bfs"] = BFSAgent()
    if DFSAgent is not None:
        agents["dfs"] = DFSAgent()
    return agents


def _normalize_algorithm(name: str) -> str:
    norm = name.strip().lower()
    if norm in ("a*", "a_star", "a-star"):
        return "astar"
    return norm


app = FastAPI(
    title="AI Lab Rock-Paper-Scissors API",
    description="Dual-AI Rock-Paper-Scissors backend powered by A* Search, Markov Chains, and Adaptive Predictors.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class GameSession:
    """Holds active agents and aggregate session telemetry."""

    def __init__(self) -> None:
        self.agents: dict[str, BaseAgent] = _create_agents()
        self.total_rounds: int = 0
        self.ai_wins: int = 0
        self.player_wins: int = 0
        self.draws: int = 0
        self.total_exec_time_ms: float = 0.0
        self.total_nodes_expanded: int = 0
        self.algorithm_usage: dict[str, int] = {}

    def reset(self) -> None:
        for agent in self.agents.values():
            agent.reset()
        self.total_rounds = 0
        self.ai_wins = 0
        self.player_wins = 0
        self.draws = 0
        self.total_exec_time_ms = 0.0
        self.total_nodes_expanded = 0
        self.algorithm_usage.clear()


session = GameSession()


@app.post("/play-round", response_model=PlayRoundResponse)
def play_round(payload: PlayRoundRequest) -> PlayRoundResponse:
    """Execute one RPS round: AI predicts & chooses first, then updates on player's move."""
    try:
        player_move = validate_move(payload.player_move)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    algo = _normalize_algorithm(payload.algorithm)
    agent = session.agents.get(algo)
    if agent is None:
        available = sorted(session.agents.keys())
        raise HTTPException(
            status_code=400,
            detail=f"Algorithm '{payload.algorithm}' is not available. Available algorithms: {available}",
        )

    # AI chooses before seeing player_move.
    decision = agent.choose_move()
    ai_move = validate_move(decision["ai_move"])
    predicted_player_move = validate_move(decision["predicted_player_move"])
    exec_time_ms = float(decision.get("execution_time_ms", 0.0))
    nodes_expanded = int(decision.get("nodes_expanded", 0))

    result = determine_result(player_move, ai_move)
    winner: Literal["ai", "player", "draw"]
    if result == "win":
        winner = "ai"
        session.ai_wins += 1
    elif result == "loss":
        winner = "player"
        session.player_wins += 1
    else:
        winner = "draw"
        session.draws += 1

    # Update the chosen agent (and keep A* history in sync if another algo was used).
    agent.update(player_move, ai_move, result)
    if algo != "astar" and "astar" in session.agents:
        session.agents["astar"].update(player_move, ai_move, result)

    session.total_rounds += 1
    session.total_exec_time_ms += exec_time_ms
    session.total_nodes_expanded += nodes_expanded
    session.algorithm_usage[algo] = session.algorithm_usage.get(algo, 0) + 1

    return PlayRoundResponse(
        round_number=session.total_rounds,
        algorithm=algo,
        player_move=player_move,
        ai_move=ai_move,
        predicted_player_move=predicted_player_move,
        result=result,
        winner=winner,
        execution_time_ms=round(exec_time_ms, 4),
        nodes_expanded=nodes_expanded,
        score={
            "ai": session.ai_wins,
            "player": session.player_wins,
            "draws": session.draws,
        },
    )


@app.post("/reset", response_model=ResetResponse)
def reset_game() -> ResetResponse:
    """Reset the game session, move history, and predictor weights."""
    session.reset()
    return ResetResponse(
        status="reset",
        message="Game session, move history, and AI weights have been reset.",
    )


@app.get("/stats")
def get_stats() -> dict[str, Any]:
    """Return session win rates, Markov transition matrix, predictor weights, and search metrics."""
    astar_agent = session.agents["astar"]
    assert isinstance(astar_agent, AStarAgent)
    history = astar_agent.history

    total = session.total_rounds
    decisive = session.ai_wins + session.player_wins
    ai_win_rate = (session.ai_wins / total) if total > 0 else 0.0
    decisive_win_rate = (session.ai_wins / decisive) if decisive > 0 else 0.0

    recent_records = [
        {
            "round": r.round_number,
            "player_move": r.player_move,
            "ai_move": r.ai_move,
            "result": r.result,
        }
        for r in history.records[-10:]
    ]

    return {
        "total_rounds": total,
        "ai_wins": session.ai_wins,
        "player_wins": session.player_wins,
        "draws": session.draws,
        "ai_win_rate": round(ai_win_rate, 4),
        "decisive_win_rate": round(decisive_win_rate, 4),
        "avg_execution_time_ms": round(session.total_exec_time_ms / total, 4) if total > 0 else 0.0,
        "avg_nodes_expanded": round(session.total_nodes_expanded / total, 2) if total > 0 else 0.0,
        "available_algorithms": sorted(session.agents.keys()),
        "algorithm_usage": dict(session.algorithm_usage),
        "move_counts": dict(history.counts),
        "move_frequencies": {k: round(v, 4) for k, v in history.get_frequencies().items()},
        "transition_matrix": {
            prev_m: {next_m: round(prob, 4) for next_m, prob in row.items()}
            for prev_m, row in history.get_transition_probabilities().items()
        },
        "adaptive_predictor": astar_agent.ensemble.get_summary(),
        "recent_history": recent_records,
    }
