import random

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from rules import MOVES, get_result

app = FastAPI()

state = {"round": 0, "score": {"player": 0, "ai": 0, "draw": 0}}


class PlayRequest(BaseModel):
    player_move: str
    algorithm: str = "random"


@app.post("/play-round")
def play_round(req: PlayRequest):
    if req.player_move not in MOVES:
        raise HTTPException(status_code=400, detail="Unknown move")

    ai_move = random.choice(MOVES)
    result = get_result(req.player_move, ai_move)

    state["round"] += 1
    key = {"player_win": "player", "ai_win": "ai", "draw": "draw"}[result]
    state["score"][key] += 1

    return {
        "round": state["round"],
        "player_move": req.player_move,
        "predicted_player_move": random.choice(MOVES),
        "ai_move": ai_move,
        "result": result,
        "algorithm": req.algorithm,
        "execution_time_ms": 0.1,
        "nodes_expanded": 0,
        "score": state["score"],
    }


@app.post("/reset")
def reset():
    state["round"] = 0
    state["score"] = {"player": 0, "ai": 0, "draw": 0}
    return {"status": "reset"}