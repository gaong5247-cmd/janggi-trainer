# SPDX-License-Identifier: GPL-3.0-or-later
"""Rules only: no calls to Fairy-Stockfish's search."""
import pyffish as sf
from common import VARIANT

def inspect(fen, moves):
    # Preserve the original position and entire history for repetition/bikjang.
    current=sf.get_fen(VARIANT,fen,moves)
    for test in (sf.is_immediate_game_end,sf.is_optional_game_end):
        done,score=test(VARIANT,fen,moves)
        if done: return current,[],sign(score)
    legal=list(sf.legal_moves(VARIANT,fen,moves))
    if not legal:
        return current,[],sign(sf.game_result(VARIANT,fen,moves))
    return current,legal,None

def sign(score):
    return float((score>0)-(score<0))

def random_opening(fen,rng,plies):
    moves=[]
    for _ in range(plies):
        _,legal,result=inspect(fen,moves)
        if result is not None: break
        moves.append(rng.choice(legal))
    return moves
