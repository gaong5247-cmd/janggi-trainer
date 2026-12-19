# SPDX-License-Identifier: GPL-3.0-or-later
"""Batched, color-paired arena and optional anytime-valid paired evidence."""
import math
import time
from dataclasses import dataclass

@dataclass
class Game:
    pair:int
    color:int
    fen:str
    moves:list


def paired_openings(a, rng, start_fen, random_opening):
    for _ in range(a.pairs):
        fen=start_fen(rng)
        yield fen,random_opening(fen,rng,a.opening_plies)


def batched_pairs(a, openings, candidate, opponent, inspect):
    """Keep active slots full; yield whole pairs in predetermined order.

    Finished scores need only two small records per opening, so an unusually
    slow first pair must not block scheduling newer pairs. Sequential tests
    still consume the prespecified prefix, never the finish order.
    """
    limit=getattr(a,"arena_parallel",16)
    openings=iter(openings)
    active=[];ready={};launched=0;recorded=0;finished=0
    steps=0;start=time.monotonic();last=start
    while recorded<a.pairs:
        live=[]
        def classify(game):
            nonlocal finished
            _,legal,end=inspect(game.fen,game.moves)
            if end is not None:
                val=end if len(game.moves)%2==game.color else -end
                ready[game.pair][game.color]=((val+1)/2,False);finished+=1
            elif len(game.moves)>=a.max_plies:
                ready[game.pair][game.color]=(.5,True);finished+=1
            else:
                live.append((game,legal))
        for game in active:classify(game)
        # Give the caller an opportunity to stop before launching more games.
        while recorded in ready and all(x is not None for x in ready[recorded]):
            pair=ready.pop(recorded);recorded+=1
            yield [x[0] for x in pair],sum(x[1] for x in pair)
        if recorded>=a.pairs:break
        # The capacity is active GAME count, not outstanding pair count.
        while launched<a.pairs and len(live)+2<=limit:
            fen,opening=next(openings)
            ready[launched]=[None,None]
            for color in (0,1):classify(Game(launched,color,fen,list(opening)))
            launched+=1
        while recorded in ready and all(x is not None for x in ready[recorded]):
            pair=ready.pop(recorded);recorded+=1
            yield [x[0] for x in pair],sum(x[1] for x in pair)
        if recorded>=a.pairs:break
        active=[g for g,_ in live]
        groups={True:[],False:[]}
        for g,legal in live:groups[len(g.moves)%2==g.color].append((g,legal))
        for is_candidate,engine,budget in ((True,candidate,a.visits),(False,opponent,a.opponent_visits or a.visits)):
            group=groups[is_candidate]
            if not group:continue
            results=engine.search([dict(fen=g.fen,moves=g.moves) for g,_ in group],budget)
            if len(results)!=len(group):raise RuntimeError("arena search batch mismatch")
            for (g,legal),report in zip(group,results):
                move=report["bestmove"]
                if move not in legal:raise RuntimeError(f"illegal arena move {move}")
                g.moves.append(move);steps+=1
        now=time.monotonic()
        if now-last>=5:
            waiting=sum(all(x is not None for x in v) for v in ready.values())
            print(f"arena progress pairs={recorded}/{a.pairs} finished_games={finished}/{2*a.pairs} ready_pairs={waiting} active={len(active)} launched_pairs={launched} batch={len(groups[True])}/{len(groups[False])} plies={steps} speed={steps/max(.001,now-start):.1f} ply/s",flush=True)
            last=now
        if not active and recorded<launched:raise RuntimeError("arena pair scheduler stalled")


def evidence(pairs):
    """Mixture betting e-values for paired scores in [0,1].

    Under independent openings and conditional expected pair score <= 1/2,
    each positive betting product is a nonnegative supermartingale. The
    mixture is too; crossing 1/alpha bounds false promotion under that null
    even when checked repeatedly. Reverse scores for loss evidence.
    This is not classical pentanomial SPRT and assumes independent sampling.
    """
    scores=[sum(pair)/2 for pair in pairs]
    bets=(.25,.5,.75,1.,1.25,1.5,1.75)
    def mixture(direction):
        logs=[sum(math.log1p(lam*direction*(x-.5)) for x in scores) for lam in bets]
        m=max(logs)
        return math.exp(min(700,m+math.log(sum(math.exp(x-m) for x in logs)/len(logs))))
    return mixture(1),mixture(-1)


def sequential_decision(pairs,capped,min_pairs=12,alpha=.05):
    if len(pairs)<min_pairs:return None
    win,loss=evidence(pairs)
    if loss>=1/alpha:return "early_reject"
    # Keep original minimum of 20 complete pairs and zero capped games.
    if len(pairs)>=20 and not capped and win>=1/alpha:return "early_promote"
    return None
