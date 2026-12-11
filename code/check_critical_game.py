#!/usr/bin/env python3
"""Exact arithmetic controls for the signed critical RPS theorem.

Run python3 check_critical_game.py (saved output: outputs/check_critical_game.txt).
All checks use only the standard library and exact Fraction arithmetic.
The script checks identities and selected witnesses; the paper proves
the infinite-horizon and universal absence statements.
"""
from fractions import Fraction as F
from itertools import combinations, product
from math import prod
import json


def require(test, label):
    if not test:
        raise ArithmeticError(label)


N = 3
M = ((0, 1, -1), (-1, 0, 1), (1, -1, 0))
NEVER = (-1, -1, -1)


def table(ordered_joins):
    result = {0: NEVER, 7: (0, 0, 0)}
    for j in range(N):
        result[1 << j] = tuple(M[i][j] for i in range(N))
    for i, j in combinations(range(N), 2):
        result[(1 << i) | (1 << j)] = tuple(
            ordered_joins[i, j] if k == i else
            ordered_joins[j, i] if k == j else F(1) for k in range(N))
    return result


def common(a):
    return {(i, j): F(a) for i in range(N) for j in range(N) if i != j}


# Sparse polynomial coefficients in (a,z0,z1,z2).  Inputs are immutable maps.
KEY = (0,) * 4


def P(x):
    return x if isinstance(x, dict) else ({KEY: F(x)} if x else {})


def add(*args):
    out = {}
    for arg in args:
        for k, v in P(arg).items():
            out[k] = out.get(k, F(0)) + v
    return {k: v for k, v in out.items() if v}


def mul(*args):
    out = P(1)
    for arg in args:
        w = {}
        for k, v in out.items():
            for l, u in P(arg).items():
                q = tuple(a + b for a, b in zip(k, l))
                w[q] = w.get(q, F(0)) + v * u
        out = {k: v for k, v in w.items() if v}
    return out


def neg(x):
    return mul(-1, x)


def var(i):
    return {tuple(int(j == i) for j in range(4)): F(1)}


def center(xs):
    avg = mul(F(1, 3), add(*xs))
    return [add(x, neg(avg)) for x in xs]


def symbolic_checks():
    a = var(0)
    z = [var(i + 1) for i in range(N)]
    pay = table(common(0))
    # Recreate every relevant payoff independently of the algebra formulas.
    expected = {
        0: (-1, -1, -1), 1: (0, -1, 1), 2: (1, 0, -1),
        3: (0, 0, 1), 4: (-1, 1, 0), 5: (0, 1, 0),
        6: (1, 0, 0), 7: (0, 0, 0),
    }
    require(pay == expected, "neutral table")
    signed = table(common(F(7, 23)))
    require([signed[k] for k in (3, 5, 6)] ==
            [(F(7, 23), F(7, 23), 1),
             (F(7, 23), 1, F(7, 23)), (1, F(7, 23), F(7, 23))],
            "signed own-pair ordering")
    q, x = [], []
    for i in range(N):
        j, k = [h for h in range(N) if h != i]
        quit_num, wait_num = {}, {}
        for flags in product((0, 1), repeat=2):
            S = sum((1 << h) * b for h, b in zip((j, k), flags))
            weight = mul(*(z[h] for h, b in zip((j, k), flags) if b))
            qpay = a if sum(flags) == 1 else pay[S | (1 << i)][i]
            quit_num = add(quit_num, mul(qpay, weight))
            if S:
                wait_num = add(wait_num, mul(pay[S][i], weight))
        m_i = add(*(mul(M[i][h], z[h]) for h in range(N)))
        expected_q = mul(a, add(z[j], z[k]))
        expected_x = add(expected_q, neg(m_i), neg(mul(z[j], z[k])))
        require(quit_num == expected_q, f"own quit numerator {i}")
        require(add(quit_num, neg(wait_num)) == expected_x,
                f"next value after forced wait {i}")
        q.append(quit_num)
        x.append(expected_x)
    for i, j in combinations(range(N), 2):
        k = 3-i-j
        left = add(mul(q[i], add(1, z[i])), neg(mul(q[j], add(1,z[j]))))
        right = mul(a, add(z[j], neg(z[i])), add(1, neg(z[k])))
        require(left == right, f"cleared Q difference {i},{j}")

    v = center(z)
    H = add(*z)
    pv2 = center([mul(u, u) for u in v])
    for i, px in enumerate(center(x)):
        mv = add(*(mul(M[i][j], v[j]) for j in range(N)))
        rhs = add(neg(mv), mul(add(mul(F(1,3),H), neg(a)), v[i]), neg(pv2[i]))
        require(px == rhs, f"centering identity {i}")
    require(all(sum(M[k][i] * M[k][j] for k in range(N)) ==
                3*(i == j)-1 for i in range(N) for j in range(N)), "M^T M")
    require(all(M[i][j] == -M[j][i] for i in range(N) for j in range(N)),
            "antisymmetry")

    y = z[0]
    den = mul(add(1,y),add(1,y))
    R = add(mul(2,a,y),neg(mul(y,y)))
    numerator = add(mul(2,a,y),neg(mul(R,den)))
    claimed = mul(y,y,add(1,neg(mul(4,a)),mul(add(2,neg(mul(2,a))),y),mul(y,y)))
    require(numerator == claimed, "scalar gap numerator and expansion")
    # Quotient rule: derivative numerator over (1+y)^3.
    require(add(mul(2,a,add(1,y)),neg(mul(4,a,y))) ==
            mul(2,a,add(1,neg(y))), "derivative numerator")
    B = F(1)
    b = F(1, 4)
    u = F(49,50)
    r = (1+b)/(1-b)
    center_error = F(2,3)*(1-1/r**2)*u
    require(u == 1+b-(1-b)/r**2 and r == F(5,3), "odds box endpoint")
    require((u+center_error+F(1,4))**2 < 3, "unused bound with 784/1875")
    require((1+F(2,3)*u)**2 < 3, "orthogonality improvement c > 1")
    require(1-b > (B+1)*b+b*b, "negative-join supremum margin")
    return {
        "exact_checks": [
            "payoff table and sign convention", "action numerators",
            "three pair differences", "zero-sum centering and matrix norms",
            "scalar gap and derivative", "positive and negative uniform margins",
        ],
        "odds_upper": str(u), "unused_center_error_bound": str(center_error),
        "negative_supremum_margin_at_b_1_over_4": str(1-b-(B+1)*b-b*b),
        "scalar_cleared_gap": "z^2*((1-4*a)+(2-2*a)*z+z^2)",
    }


def outcomes(R, p, which=None, quit_now=False):
    """Terminal law on one row; W means continuation mass."""
    mass = F(0)
    pay = [F(0)]*N
    joint = F(0)
    allowed = p[:]
    if which is not None:
        allowed[which] = F(int(quit_now))
    for bits in product((0,1), repeat=N):
        s = sum(1 << i for i in range(N) if bits[i])
        w = prod(allowed[i] if bits[i] else 1-allowed[i] for i in range(N))
        if not s:
            mass += w
        else:
            joint += w if s.bit_count() > 1 else 0
            for i in range(N):
                pay[i] += w*R[s][i]
    return mass, pay, joint


def stationary():
    z = F(1,2)
    a = (1+z)**2/(2*(2+z))
    p = [z/(1+z)]*N
    R = table(common(a))
    surv, payoff, joint = outcomes(R,p)
    v = [u/(1-surv) for u in payoff]
    require((a,p[0],v[0]) == (F(9,20),F(1,3),F(1,5)), "stationary sample")
    for i in range(N):
        for quit_now in (False,True):
            s,g,_ = outcomes(R,p,i,quit_now)
            require(g[i]+s*v[i] == v[i], "stationary one-action Bellman")
            if not quit_now:
                require(s < 1, "stationary opponent funding")
    return {"a":str(a),"odds":str(z),"quit_probability":str(p[0]),
            "value_each":str(v[0]),"joint_terminal":str(joint/(1-surv))}


def Q(a,z):
    return 2*a*z/(1+z)**2


def Rnext(a,z):
    return z*(2*a-z)


GRID = 1 << 100


def inverse_enclosure(a,target,cut):
    # Q strictly increases on [0,1); a positive grid bracket enclosing the root
    # is narrowed by exact comparisons, with no inexact evaluations.
    l,h = 0, min(GRID-1, (cut.numerator*GRID + cut.denominator-1)//cut.denominator)
    require(Q(a,F(l,GRID)) <= target <= Q(a,F(h,GRID)), "initial inverse bracket")
    while h-l > 1:
        m = (l+h)//2
        if Q(a,F(m,GRID)) <= target:
            l = m
        else:
            h = m
    L,H = F(l,GRID), F(h,GRID)
    require(Q(a,L) <= target <= Q(a,H), "final inverse bracket")
    return L,H


def step(a,L,H):
    require(0<L<=H<a, "R increasing on traversed box")
    lower_target, upper_target = Rnext(a,L), Rnext(a,H)
    l = inverse_enclosure(a,lower_target,H)[0]
    h = inverse_enclosure(a,upper_target,H)[1]
    require(0<l<=h<L, "certified strict descending branch")
    require(Q(a,l) <= lower_target <= upper_target <= Q(a,h),
            "monotone interval image inclusion")
    return l,h


def transient(a):
    l = h = a/2
    data = {"0":[str(l),str(h)]}
    for t in range(1,65):
        l,h = step(a,l,h)
        if t in (1,8,32,64):
            data[str(t)]=[str(l),str(h)]
    # Independent tiny-odds probe of the leading decrement constant, using a
    # fresh inverse bracket (not a fit to the first 64 values).
    z = F(1,10**8)
    L,H = step(a,z,z)
    deg = 2 if a<F(1,4) else 3
    expected = (1-4*a)/(2*a) if deg==2 else F(3)
    ratio_lo,ratio_hi = (z-H)/z**deg, (z-L)/z**deg
    require(expected-F(1,10000) <= ratio_lo <= ratio_hi <= expected+F(1,10000),
            "tiny-odds decrement bracket")
    return {"a":str(a),"odds_brackets":data,
            "leading_decrement_degree":deg,
            "leading_decrement_coefficient":str(expected),
            "asymptotic_odds_constant_for_1_over_t":str(1/expected) if deg==2 else None,
            "asymptotic_inverse_square_increment":str(2*expected) if deg==3 else None,
            "tiny_probe_ratio_bracket":[str(ratio_lo),str(ratio_hi)]}


def periodic_values(R, rows, start, player=None):
    alive = F(1)
    value = [F(0)]*N
    J = F(0)
    for d in range(N):
        row = rows[(start+d)%N]
        S,U,j = outcomes(R,row,player,False)
        for i in range(N):
            value[i] += alive*U[i]
        J += alive*j
        alive *= S
    require(alive<1, "periodic funding")
    return [x/(1-alive) for x in value], J/(1-alive)


def approximation(label,joins,delta):
    R = table(joins)
    rows = [[delta if k==j else F(0) for k in range(N)] for j in range(N)]
    greatest = F(0)
    positive = max([F(0)]+list(joins.values()))
    for start in range(N):
        truthful,J = periodic_values(R,rows,start)
        require(J==0 and all(abs(x)<=delta for x in truthful), "pure honest bound")
        for i in range(N):
            never = periodic_values(R,rows,start,i)[0][i]
            # For each residue r, waiting for an extra full opponent-cycle
            # gives A_m=(1-q^m)*Never+q^m*A_0. Thus these four options exhaust
            # optimal stopping against deterministic periodic opponent hazards.
            pay = [never]
            prefix, survival = F(0), F(1)
            for d in range(N):
                row = rows[(start+d)%N]
                _,stop,_ = outcomes(R,row,i,True)
                pay.append(prefix+survival*stop[i])
                s,u,_ = outcomes(R,row,i,False)
                prefix += survival*u[i]
                survival *= s
            G = max(pay)-truthful[i]
            require(0<=G<=(2+positive)*delta, "exact periodic arbitrary-stop control")
            greatest = max(greatest,G)
    return {"joins":label,"delta":str(delta),"joint_terminal":"0",
            "max_all_phase_regret":str(greatest),"analytic_bound":str((2+positive)*delta)}


def main():
    output = {
        "scope": "payoff and polynomial identities plus exact selected arithmetic controls, not a computer proof of universal nonexistence",
        "status": "PASS",
        "identities": symbolic_checks(),
        "stationary": stationary(),
        "nonstationary": [transient(a) for a in (F(1,10),F(1,4))],
        "zero_joint_approximation": [
            approximation(label, joins, delta)
            for delta in (F(1,100),F(1,10000))
            for label,joins in (
                ("neutral",common(0)),
                ("negative ordered unequal",
                    {(i,j):-F(k,24) for k,(i,j) in enumerate(common(0),1)}),
                ("positive critical",common(F(1,4))),
            )
        ],
    }
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
