BEATS = {
    "rock": ["scissors", "fire"],
    "paper": ["rock", "water"],
    "scissors": ["paper", "water"],
    "water": ["rock", "fire"],
    "fire": ["paper", "scissors"],
}

MOVES = list(BEATS.keys())


def get_result(player_move: str, ai_move: str) -> str:
    if player_move == ai_move:
        return "draw"
    if ai_move in BEATS[player_move]:
        return "player_win"
    return "ai_win"