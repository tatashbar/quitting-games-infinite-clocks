#!/usr/bin/env python3
"""Exact controls for the open payoff set of Section 8 (Theorem 2).

Usage: python3 check_open_payoff_set.py (saved output: outputs/check_open_payoff_set.txt)
Uses only the standard library. Not a certificate of the analytical
nonexistence theorem or an exhaustive test of the raw payoff box.
"""
from fractions import Fraction as F
from itertools import combinations
from math import prod
import json


def ck(test, message):
    if not test:
        raise ArithmeticError(message)


P = (0, 2, 1)  # chronological inverse-harm order
N = 3
RHO = F(9, 1000)
A = F(1, 20)
FAV = F(51, 50)
ADV = -F(49, 50)
M = ((0,FAV,ADV),(ADV,0,FAV),(FAV,ADV,0))


def box_and_drift():
    radius = 2*RHO
    row_boxes = {
        "favorable_singleton": (FAV-radius,FAV+radius),
        "harmful_singleton": (ADV-radius,ADV+radius),
        "own_pair": (A-radius,A+radius),
        "own_triple": (A-radius,A+radius),
        "passive_pair": (1-radius,1+radius),
        "never": (-1-radius,-1+radius),
    }
    for name, lb, ub in (
        ("favorable_singleton",F(95,100),F(105,100)),
        ("harmful_singleton",-F(105,100),-F(95,100)),
        ("own_pair",F(0),F(1,10)),
        ("own_triple",F(0),F(1,10)),
    ):
        L,U = row_boxes[name]
        ck(lb<L<=U<ub, "strict normalized bounds: "+name)
    ck(row_boxes["passive_pair"][0]>F(9,10) and row_boxes["never"][1]<0,
       "passive multiquit and Never strict")
    c = min(sum(M[i][j] for i in range(N)) for j in range(N))-2*radius
    ck(c==F(1,250)>0, "column sum tilt safely positive")
    r = (F(105,100)+F(1,10))/(F(95,100)-F(1,10))
    k = (F(9,10)-F(1,10))-F(1,5)*(1+r)
    ck(r==F(23,17) and k==F(28,85)>0, "odds coefficient")
    delet_f = (FAV-A-radius,FAV-A+radius)
    delet_h = (ADV-A-radius,ADV-A+radius)
    ratio = -delet_h[1]/delet_f[1]
    ck(delet_f[1]==F(247,250) and delet_h[1]==-F(253,250)
       and ratio==F(253,247)>1, "unused bounds 247/250 and -253/250")
    # Not used in the paper: the three oriented pairs form a cycle, and the
    # cube of the ratio of the two bounds above exceeds 1.
    orient = [(i,j) if M[i][j]>0 else (j,i) for i,j in combinations(range(N),2)]
    ck(sorted(i for i,j in orient)==sorted(j for i,j in orient)==list(range(N))
       and ratio**N>1,"unused: cycle of pairs, cube of the ratio exceeds 1")
    return {
        "raw_sup_radius":str(RHO),
        "normalized_entry_radius":str(radius),
        "normalized_boxes":{name:[str(L),str(U)] for name,(L,U) in row_boxes.items()},
        "normalized_singleton_column_sum_lower":str(c),
        "max_cyclic_odds_ratio":str(r),
        "negative_quadratic_drift_coefficient":str(k),
        "unused_bound_favorable_upper":str(delet_f[1]),
        "unused_bound_harmful_upper":str(delet_h[1]),
        "unused_bound_ratio":str(ratio),
        "unused_bound_ratio_cubed":str(ratio**N),
    }


def row_pay(i,row,mode,a):
    j,p = row
    if mode=="truth":
        return 1-p,p*M[i][j]
    if mode=="wait":
        if i==j:
            return F(1),F(0)
        return 1-p,p*M[i][j]
    if mode=="quit":
        return F(0), (p*a if i!=j else F(0))
    raise ValueError(mode)


def cycle_v(rows,i,mode,a):
    s,g = F(1),F(0)
    for row in rows:
        q,x = row_pay(i,row,mode,a)
        g += s*x
        s *= q
    ck(s<1, "funding")
    return g/(1-s)


def phase_v(rows,i,mode,a):
    n = len(rows)
    v0 = cycle_v(rows,i,mode,a)
    incoming = [F(0)]*n
    v = v0
    for k in reversed(range(n)):
        q,g = row_pay(i,rows[k],mode,a)
        v = g+q*v
        incoming[k] = v
    ck(v==v0, "periodic Bellman closure")
    return incoming


def phase_br(rows,i,a):
    # Terminal continuation always Wait is the actual Never deviation,
    # which still faces eventual opponent termination. Against this
    # deterministic periodic hazard chart, any fixed quit date r+mP gives
    # a convex combination of the payoff for residue r in the first lap
    # and the never-quit value. Thus a Bellman backward pass covering one
    # complete lap (two laps in total to cover every initial phase using
    # the same endpoint) is globally exact over all randomized stops.
    n = len(rows)
    best = [None]*n
    v = cycle_v(rows,i,"wait",a)
    for k in reversed(range(2*n)):
        row = rows[k%n]
        s,g = row_pay(i,row,"wait",a)
        _,q = row_pay(i,row,"quit",a)
        v = max(q,g+s*v)
        if k<n:
            best[k] = v
    return best


def center(L):
    h = F(2,51)
    fine = [F(2,51*L-2*j) for j in range(L)]
    ck(prod(1-p for p in fine)==1-h, "telescoping rational subdivision")
    ck(max(fine)==F(2,49*L+2), "exact maximal subhazard")
    coarse = [(i,h) for i in P]
    refined = [(i,p) for i in P for p in fine]
    truth = [phase_v(refined,i,"truth",A) for i in range(N)]
    coarse_v = [phase_v(coarse,i,"truth",F(0)) for i in range(N)]
    for k in range(3):
        actor = P[k]
        ck(coarse_v[actor][k]==coarse_v[actor][(k+1)%3]==0,
           "neutral coarse actor tied, both endpoints")
        ck(all(truth[i][k*L]==coarse_v[i][k] for i in range(N)),
           "refined chart preserves coarse endpoint values")
    greatest=F(0)
    peak = [None,None]
    for i in range(N):
        br = phase_br(refined,i,A)
        neutral = phase_br(refined,i,F(0))
        for k,u in enumerate(truth[i]):
            ck(u>=0 and neutral[k]==u, "neutral exact all-phase best response")
            G = br[k]-u
            ck(0<=G<=A*max(fine), "positive joining all-phase exact regret")
            if G>greatest:
                greatest=G
                peak=[k,i]
    ck(A*max(fine)==F(1,10*(49*L+2)), "closed-form regret cap")
    return {
        "subdivision_length":L,"period":len(refined),"coarse_hazard":str(h),
        "min_subhazard":str(min(fine)),"max_subhazard":str(max(fine)),
        "neutral_exact_phase_values":[[str(coarse_v[i][k]) for i in range(N)]
                                      for k in range(3)],
        "joint_terminal":"0","regret_bound":str(A*max(fine)),
        "exact_max_over_all_phases_and_stops":str(greatest),
        "peak_phase_and_player_zero_based":peak,
    }


def main():
    print(json.dumps({
        "status":"PASS",
        "scope": "exact constants, telescoping subdivisions and explicit payoff/stop controls; global drift-to-nonexistence is mathematical, not a computational claim",
        "arithmetic_bounds":box_and_drift(),
        "chronological_emitter_order":list(P),
        "rational_center_controls":[center(L) for L in (1,8,128)],
    },indent=2,sort_keys=True))


if __name__=="__main__":
    main()
