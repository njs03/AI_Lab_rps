"""Tests for AI Brain Core: BaseAgent, MoveHistory predictors, A* agent, and FastAPI server."""

from __future__ import annotations

import random
import sys
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ai.astar_agent import AStarAgent  # noqa: E402
from ai.base import MOVES, BaseAgent, determine_result  # noqa: E402
from ai.history import (  # noqa: E402
    AdaptiveEnsemblePredictor,
    FrequencyPredictor,
    MarkovPredictor,
    MoveHistory,
    NGramPredictor,
    RandomPredictor,
)
from main import app  # noqa: E402


def test_determine_result() -> None:
    assert determine_result("rock", "paper") == "win"
    assert determine_result("rock", "scissors") == "loss"
    assert determine_result("rock", "rock") == "draw"


def test_history_and_predictors() -> None:
    history = MoveHistory()
    # Feed a cyclic pattern: rock -> paper -> scissors -> rock -> paper -> scissors
    seq = ["rock", "paper", "scissors"] * 4
    for m in seq:
        history.log(m, "rock", determine_result(m, "rock"))

    assert history.total_rounds == 12
    assert history.counts == {"rock": 4, "paper": 4, "scissors": 4}

    markov_dist = MarkovPredictor().predict_distribution(history)
    # Last move was scissors -> next in cycle is rock.
    assert markov_dist["rock"] > markov_dist["paper"]
    assert markov_dist["rock"] > markov_dist["scissors"]

    ngram_dist = NGramPredictor().predict_distribution(history)
    assert ngram_dist["rock"] > ngram_dist["paper"]

    freq_dist = FrequencyPredictor().predict_distribution(history)
    assert abs(sum(freq_dist.values()) - 1.0) < 1e-9

    rand_dist = RandomPredictor().predict_distribution(history)
    assert all(abs(v - 1.0 / 3.0) < 1e-9 for v in rand_dist.values())


def test_adaptive_weighting_boosts_winner() -> None:
    history = MoveHistory()
    ensemble = AdaptiveEnsemblePredictor(rng=random.Random(7))

    # Player always plays rock; frequency/markov/ngram will quickly predict rock -> counter paper.
    for _ in range(15):
        ensemble.prepare_predictions(history)
        ensemble.update_weights("rock", history)
        history.log("rock", "paper", "win")

    summary = ensemble.get_summary()
    assert abs(sum(summary["weights"].values()) - 1.0) < 1e-3
    assert summary["weights"]["random"] < summary["weights"]["markov"]


def test_astar_agent_interface_and_learning() -> None:
    agent = AStarAgent(lookahead_depth=3, rng=random.Random(123))
    assert isinstance(agent, BaseAgent)

    first = agent.choose_move()
    assert set(first.keys()) == {
        "ai_move",
        "predicted_player_move",
        "execution_time_ms",
        "nodes_expanded",
    }
    assert first["ai_move"] in MOVES
    assert first["predicted_player_move"] in MOVES
    assert first["execution_time_ms"] >= 0.0
    assert first["nodes_expanded"] >= 1

    # Train against a rock-only player; A* should reliably pick paper.
    wins = 0
    for r in range(30):
        decision = agent.choose_move()
        res = determine_result("rock", decision["ai_move"])
        if r >= 10 and res == "win":
            wins += 1
        agent.update("rock", decision["ai_move"], res)

    assert wins >= 18


def test_fastapi_endpoints_and_cors() -> None:
    client = TestClient(app)

    reset_resp = client.post("/reset")
    assert reset_resp.status_code == 200
    assert reset_resp.json()["status"] == "reset"

    play_resp = client.post(
        "/play-round",
        json={"player_move": "rock", "algorithm": "astar"},
        headers={"Origin": "http://localhost:5173"},
    )
    assert play_resp.status_code == 200
    assert play_resp.headers.get("access-control-allow-origin") in ("*", "http://localhost:5173")
    data = play_resp.json()
    assert data["round_number"] == 1
    assert data["algorithm"] == "astar"
    assert data["player_move"] == "rock"
    assert data["ai_move"] in MOVES
    assert data["predicted_player_move"] in MOVES
    assert data["result"] in ("win", "loss", "draw")
    assert data["winner"] in ("ai", "player", "draw")
    assert data["nodes_expanded"] >= 1

    stats_resp = client.get("/stats")
    assert stats_resp.status_code == 200
    stats = stats_resp.json()
    assert stats["total_rounds"] == 1
    assert "transition_matrix" in stats
    assert "adaptive_predictor" in stats

    bad_move = client.post("/play-round", json={"player_move": "lizard", "algorithm": "astar"})
    assert bad_move.status_code == 400

    bad_algo = client.post("/play-round", json={"player_move": "rock", "algorithm": "unknown"})
    assert bad_algo.status_code == 400

    reset_resp2 = client.post("/reset")
    assert reset_resp2.status_code == 200
    assert client.get("/stats").json()["total_rounds"] == 0
