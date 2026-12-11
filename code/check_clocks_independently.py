#!/usr/bin/env python3
"""Second, separately written computation for the paper
"Exact Equilibrium and Infinite Clocks in Three-Player Quitting Games".

Standard library only; exact rational arithmetic (fractions.Fraction) and
integer square roots (math.isqrt) with outward-directed integer bounds.  No floating point
enters any test; floats are used only to print short decimal summaries.

Usage: python3 check_clocks_independently.py [steps]   (default steps 1000000)

Parts
 A  stage equations (6.1)-(6.2) of Section 6, the difference formula for Q,
    the centering identity for PX, the projection norm identities,
    the neutral identity sum_i p_i C_i = 3 p1 p2 p3, and the two
    pair identities of the negative case, all from the payoff table
    built from the words of Definition 3.1.  Each identity is polynomial of
    low degree in each variable after clearing the stated denominators;
    it is checked on a grid with more points per variable than that
    degree, which proves it.
 B  constants of Lemma 6.3 and (6.7) (r, 49/50, 49/75, c > 1) and the margin
    (1-b) > 2b+b^2 for all b <= 1/4.
 C  the odds recursion F(z_{t+1}) = R(z_t) solved in closed form with
    rigorous integer enclosures over many steps; asymptotic ratios.
 D  the stationary side a > 1/4.
 E  the three-phase approximation in the critical game (optimal
    stopping by exact policy iteration).
 F  the open set of Section 8: constants, random tables in the raw cube,
    the cyclic calendar, subdivision, all-phase regret; sampled drift
    inequality.
"""
from fractions import Fraction as Fr
from itertools import product, combinations
from math import isqrt
import random
import sys

FAILS = []


def check(cond, label):
    if not cond:
        FAILS.append(label)
        print("FAIL:", label)


N = 3
# singleton payoffs, recipient row, quitter column (Definition 3.1)
SING = ((0, 1, -1), (-1, 0, 1), (1, -1, 0))


def table_from_words(r):
    """Terminal payoff of every coalition, built from the text of Definition 3.1.
    r[(i, j)] is the payoff of quitter i at the pair exit {i, j}."""
    pay = {frozenset(): (Fr(-1),) * 3}
    for q in range(3):
        pay[frozenset([q])] = tuple(Fr(SING[i][q]) for i in range(3))
    for i, j in combinations(range(3), 2):
        v = []
        for k in range(3):
            if k == i:
                v.append(Fr(r[(i, j)]))
            elif k == j:
                v.append(Fr(r[(j, i)]))
            else:
                v.append(Fr(1))
        pay[frozenset([i, j])] = tuple(v)
    pay[frozenset([0, 1, 2])] = (Fr(0),) * 3
    return pay


def common(a):
    return {(i, j): Fr(a) for i in range(3) for j in range(3) if i != j}


def stage(pay, p, i):
    """Player i facing opponents' hazards p (own entry ignored).
    Returns (quit value, immediate wait payoff, all-Wait probability)."""
    opp = [j for j in range(3) if j != i]
    quit_v = Fr(0)
    wait_v = Fr(0)
    none = Fr(1)
    for bits in product((0, 1), repeat=2):
        T = frozenset(j for j, b in zip(opp, bits) if b)
        w = Fr(1)
        for j, b in zip(opp, bits):
            w *= p[j] if b else 1 - p[j]
        quit_v += w * pay[T | {i}][i]
        if T:
            wait_v += w * pay[T][i]
        else:
            none = w
    return quit_v, wait_v, none


def part_A():
    print("== A: stage identities (grid proofs)")
    zs = [Fr(1, 7), Fr(2, 5), Fr(3, 4), Fr(5, 3)]  # 4 points per variable
    as_ = [Fr(1, 9), Fr(1, 4), Fr(3, 7), Fr(2)]
    n = 0
    for a in as_:
        pay = table_from_words(common(a))
        for z in product(zs, repeat=3):
            p = [x / (1 + x) for x in z]
            H = sum(z)
            v = [x - H / 3 for x in z]
            Q, X = [], []
            for i in range(3):
                j, k = [h for h in range(3) if h != i]
                qv, wv, none = stage(pay, p, i)
                Xi = (qv - wv) / none          # active indifference
                Mz = sum(SING[i][h] * z[h] for h in range(3))
                check(qv == a * (z[j] + z[k]) / ((1 + z[j]) * (1 + z[k])), "Q formula")
                check(Xi == a * (z[j] + z[k]) - Mz - z[j] * z[k], "X formula")
                Q.append(qv)
                X.append(Xi)
                n += 1
            for i, j in combinations(range(3), 2):
                k = 3 - i - j
                check(Q[i] - Q[j] == a * (p[j] - p[i]) * (1 - 2 * p[k]), "Q difference")
                check(abs(Q[i] - Q[j]) <= a * abs(z[i] - z[j]), "Q Lipschitz")
            mX = sum(X) / 3
            v2 = [x * x for x in v]
            mv2 = sum(v2) / 3
            for i in range(3):
                Mv = sum(SING[i][h] * v[h] for h in range(3))
                check(X[i] - mX == -Mv + (H / 3 - a) * v[i] - (v2[i] - mv2), "PX identity")
            # ||Pw||^2 = (1/3) sum_{i<j} (w_i - w_j)^2 with w = X
            PX2 = sum((x - mX) ** 2 for x in X)
            check(PX2 == sum((X[i] - X[j]) ** 2 for i, j in combinations(range(3), 2)) / 3,
                  "projection norm")
            # ||M v||^2 = 3 ||v||^2 and <Mv, v> = 0 on the zero-sum plane
            Mv = [sum(SING[i][h] * v[h] for h in range(3)) for i in range(3)]
            check(sum(x * x for x in Mv) == 3 * sum(x * x for x in v), "|Mv|^2 = 3|v|^2")
            check(sum(x * y for x, y in zip(Mv, v)) == 0, "Mv orthogonal to v")
            # norm bound (6.7) with max|v_i| <= 49/75 replaced by the actual max
            if max(z) <= Fr(49, 50):
                m = max(abs(x) for x in v)
                check(m <= Fr(49, 75), "|v_i| <= 49/75")
                # test of ||PX|| >= (sqrt3 - m)||v|| with a rational lower bound of sqrt3
                nv2 = sum(x * x for x in v)
                if nv2:
                    s3_lo = Fr(17320508, 10000000)  # < sqrt 3
                    check(s3_lo * s3_lo < 3, "sqrt3 lower")
                    check(PX2 >= (s3_lo - m) ** 2 * nv2, "norm inequality (6.7)")
    print("  stage formulas Q_i, X_i checked at", n, "grid points (degree <= 1 in a, z_j, z_k)")
    # neutral identity: sum_i p_i C_i = 3 p1 p2 p3, C_i = Wait then Quit (worth 0)
    pay0 = table_from_words(common(0))
    ps = [Fr(0), Fr(1, 3), Fr(1, 2), Fr(5, 6)]
    for p in product(ps, repeat=3):
        S = Fr(0)
        for i in range(3):
            qv, wv, none = stage(pay0, list(p), i)
            check(qv == 0, "neutral Quit value is zero")
            S += p[i] * (wv + none * 0)
        check(S == 3 * p[0] * p[1] * p[2], "neutral sum p_i C_i = 3 p1p2p3")
    print("  neutral identity sum p_i C_i = 3 p1 p2 p3 checked on 4^3 grid")
    # negative case pair identities: i favored by j (SING[i][j] = 1), j adverse
    cnt = 0
    for i, j in [(0, 1), (1, 2), (2, 0)]:
        check(SING[i][j] == 1 and SING[j][i] == -1, "orientation")
        k = 3 - i - j
        for uij, uji, p_, q_ in product([Fr(1, 10), Fr(1, 4), Fr(1, 3)], [Fr(1, 8), Fr(1, 5), Fr(1, 2)],
                                        [Fr(1, 5), Fr(1, 2), Fr(2, 3)], [Fr(1, 7), Fr(1, 3), Fr(3, 4)]):
            r = common(0)
            r[(i, j)] = -uij
            r[(j, i)] = -uji
            r[(i, k)] = r[(k, i)] = r[(j, k)] = r[(k, j)] = Fr(-1, 10)
            pay = table_from_words(r)
            hz = [Fr(0)] * 3
            hz[i], hz[j] = p_, q_
            qv, wv, none = stage(pay, hz, i)
            check((qv - wv) / none == -(1 + uij) * q_ / (1 - q_), "X_i negative pair")
            qv, wv, none = stage(pay, hz, j)
            check((qv - wv) / none == (1 - uji) * p_ / (1 - p_), "X_j negative pair")
            check(sum(pay[frozenset([i, j])]) == 1 - uij - uji, "pair sum")
            cnt += 1
    print("  negative-case pair identities checked,", cnt, "points per orientation x 3")


def part_B():
    print("== B: constants of Lemma 6.3 and the negative margin")
    def g(a):
        r = (1 + a) / (1 - a)
        return 1 + a - (1 - a) / r ** 2
    a = Fr(1, 4)
    check((1 + a) / (1 - a) == Fr(5, 3), "r at 1/4")
    check(g(a) == Fr(49, 50), "49/50")
    # g increasing on (0, 1/4]: g'(a) = 1 + [3(1-a)^2(1+a) + 2(1-a)^3]/(1+a)^3 > 0 ;
    # check exactly the derivative numerator is positive on a fine grid and the values increase
    prev = None
    for m in range(1, 1001):
        x = Fr(m, 4000)
        val = g(x)
        if prev is not None:
            check(val > prev, "g increasing")
        prev = val
        check((1 + x) ** 3 + 3 * (1 - x) ** 2 * (1 + x) + 2 * (1 - x) ** 3 > 0, "g' numerator")
    check(Fr(2, 3) * Fr(49, 50) == Fr(49, 75), "49/75 = (2/3)(49/50)")
    check((1 + Fr(49, 75)) ** 2 < 3, "c = sqrt3 - 49/75 > 1")
    # sampled: positive triples with all X_i >= 0 obey z_f <= r z_h, z_f/z_h >= r^-2, max z <= g(a)
    rng = random.Random(20261211)
    kept = 0
    worst = Fr(0)
    for _ in range(20000):
        a = Fr(rng.randint(1, 250), 1000)
        r0 = (1 + a) / (1 - a)
        base = Fr(rng.randint(1, 10 ** 6), 10 ** 6)
        z = [base * (1 + (r0 - 1) * Fr(rng.randint(-10 ** 4, 10 ** 4), 10 ** 4)) for _ in range(3)]
        if min(z) <= 0:
            continue
        ok = True
        for i in range(3):
            j, k = [h for h in range(3) if h != i]
            Mz = sum(SING[i][h] * z[h] for h in range(3))
            if a * (z[j] + z[k]) - Mz - z[j] * z[k] < 0:
                ok = False
        if not ok:
            continue
        kept += 1
        r = (1 + a) / (1 - a)
        for i in range(3):
            f = [h for h in range(3) if SING[i][h] == 1][0]
            hh = [h for h in range(3) if SING[i][h] == -1][0]
            check(z[f] <= r * z[hh], "z_f <= r z_h")
            check(z[f] / z[hh] >= 1 / r ** 2, "z_f/z_h >= r^-2")
        check(max(z) <= g(a), "z <= g(a)")
        worst = max(worst, max(z) / g(a))
    print("  r(1/4)=5/3, bound g(1/4)=49/50, g increasing on a grid of 1000 points; (1+49/75)^2 < 3")
    print("  sampled triples with all X_i >= 0:", kept, "; largest max(z)/g(a) =", float(worst))
    # negative case: 1 - b > 2b + b^2 for all 0 < b <= 1/4 (left side decreases, right increases)
    b = Fr(1, 4)
    check(1 - b - (2 * b + b * b) == Fr(3, 16), "margin 3/16 at b = 1/4")
    print("  (1-b) - (2b+b^2) = 3/16 at b = 1/4, and it decreases in b")


# ---------- C: odds recursion with integer enclosures ----------

def step_enclosure(A, B, Zlo, Zhi, K):
    """z in [Zlo, Zhi] / 2^K with 0 < z < a = A/B.  Returns enclosure of the
    unique w in (0, 1) with F(w) = R(z), F(w) = 2aw/(1+w)^2, R(z) = 2az - z^2.
    w = c / ((a - c) + sqrt(a^2 - 2ac)), c = R(z); w increases with c and c
    increases with z on (0, a)."""
    Nn = 1 << K
    out = []
    for Z, lower in ((Zlo, True), (Zhi, False)):
        Cn = 2 * A * Z * Nn - B * Z * Z          # c = Cn / (B N^2)
        S2 = A * A * Nn * Nn - 2 * A * Cn         # sqrt(a^2-2ac) = sqrt(S2)/(B N)
        sl = isqrt(S2)
        su = sl if sl * sl == S2 else sl + 1
        # W = w N = Cn N / (A N^2 - Cn + N sqrt(S2))
        if lower:
            den = A * Nn * Nn - Cn + Nn * su
            out.append((Cn * Nn) // den)
        else:
            den = A * Nn * Nn - Cn + Nn * sl
            out.append(-((-Cn * Nn) // den))
    return out[0], out[1]


def part_C(steps):
    print("== C: odds recursion, closed-form root with integer enclosures, K = 224 bits")
    K = 224
    Nn = 1 << K
    # (1) agreement with the enclosures printed by check_critical_game.py at t = 64 from z0 = a/2
    pkg = {
        (1, 10): {64: (Fr(2740413394525857702187137237, 633825300114114700748351602688),
                       Fr(2740413394525857702187137249, 633825300114114700748351602688))},
        (1, 4): {64: (Fr(55049739329529186640827592855, 1267650600228229401496703205376),
                      Fr(27524869664764593320413796443, 633825300114114700748351602688))},
    }
    results = {}
    for (A, B) in [(1, 10), (1, 8), (1, 5), (6, 25), (1, 4)]:
        a = Fr(A, B)
        lo = (A * Nn) // (2 * B)              # enclosure of z0 = a/2
        hi = -((-A * Nn) // (2 * B))
        check(Fr(lo, Nn) <= a / 2 <= Fr(hi, Nn), "z0 = a/2 enclosed")
        marks = {}
        checkpoints = {64, 1000, 10000, 100000, steps // 10, steps}
        prev_hi = hi
        for t in range(1, steps + 1):
            nlo, nhi = step_enclosure(A, B, lo, hi, K)
            check(0 < nlo <= nhi < lo, "strict decrease (next enclosure below current)")
            if not (0 < nlo <= nhi < A * Nn // B):
                check(False, "enclosure inside (0, a)")
                break
            lo, hi = nlo, nhi
            if t in checkpoints:
                marks[t] = (Fr(lo, Nn), Fr(hi, Nn))
        results[(A, B)] = marks
        if (A, B) in pkg:
            plo, phi = pkg[(A, B)][64]
            mlo, mhi = marks[64]
            check(mlo <= phi and plo <= mhi, "agrees with check_critical_game.py at t = 64")
            print(f"  a = {a}: t = 64 enclosure [{float(mlo):.15e}, {float(mhi):.15e}] meets the enclosure of check_critical_game.py")
        T = steps
        zlo, zhi = marks[T]
        width = zhi - zlo
        if a < Fr(1, 4):
            k = (1 - 4 * a) / (2 * a)
            line = []
            for t in sorted(marks):
                l, h = marks[t]
                line.append(f"t={t}: t*z_t*(1-4a)/(2a) in [{float(t * l * k):.6f}, {float(t * h * k):.6f}]")
            t1, t2 = steps // 10, steps
            inc_lo = (1 / marks[t2][1] - 1 / marks[t1][0]) / (t2 - t1)
            inc_hi = (1 / marks[t2][0] - 1 / marks[t1][1]) / (t2 - t1)
            print(f"  a = {a} (limit of t*z_t: 2a/(1-4a) = {2 * a / (1 - 4 * a)}):")
            for s in line:
                print("    " + s)
            print(f"    mean increment of 1/z_t over [{t1},{t2}] in [{float(inc_lo):.6f}, {float(inc_hi):.6f}],"
                  f" claimed limit (1-4a)/(2a) = {k}")
        else:
            print(f"  a = 1/4 (claimed z_t ~ (6t)^(-1/2)):")
            for t in sorted(marks):
                l, h = marks[t]
                print(f"    t={t}: 6t*z_t^2 in [{float(6 * t * l * l):.6f}, {float(6 * t * h * h):.6f}]")
            t1, t2 = steps // 10, steps
            inc_lo = (1 / marks[t2][1] ** 2 - 1 / marks[t1][0] ** 2) / (t2 - t1)
            inc_hi = (1 / marks[t2][0] ** 2 - 1 / marks[t1][1] ** 2) / (t2 - t1)
            print(f"    mean increment of 1/z_t^2 over [{t1},{t2}] in [{float(inc_lo):.6f}, {float(inc_hi):.6f}], claimed limit 6")
        print(f"    enclosure width at t = {T}: {float(width):.3e}")
    # (2) every z0 in (0, 2a) has a next odds value in (0, z0): sample points incl. near 2a
    for (A, B) in [(1, 10), (1, 4)]:
        a = Fr(A, B)
        for z0 in [a / 1000, a / 2, a, 3 * a / 2, 2 * a - Fr(1, 10 ** 6)]:
            c = 2 * a * z0 - z0 * z0
            check(0 < c <= a / 2, "R(z0) in (0, F(1)]")
            # the root in (0,1): F(w) = c ; bracket by bisection on exact F
            lo_, hi_ = Fr(0), Fr(1)
            for _ in range(80):
                mid = (lo_ + hi_) / 2
                if 2 * a * mid / (1 + mid) ** 2 < c:
                    lo_ = mid
                else:
                    hi_ = mid
            check(0 < lo_ and hi_ < z0, "next odds in (0, z0)")
    print("  next odds lies in (0, z0) for sample z0 in (0, 2a) including 2a - 10^-6 (a = 1/10, 1/4)")
    # (3) no positive fixed point for a <= 1/4: z^2 + (2-2a) z + (1-4a) > 0 for z > 0
    print("  for a <= 1/4 the gap polynomial z^2 + (2-2a)z + (1-4a) has positive coefficients: no fixed point")


# ---------- D: stationary side ----------

def part_D():
    print("== D: stationary exact equilibria for a > 1/4")
    for z in [Fr(1, 10), Fr(1, 2), Fr(1), Fr(3), Fr(10)]:
        a = (1 + z) ** 2 / (2 * (2 + z))
        check(a > Fr(1, 4), "a > 1/4")
        check(z * z + (2 - 2 * a) * z + (1 - 4 * a) == 0, "root of gap polynomial")
        check(0 < z < 2 * a, "0 < z < 2a")
        check(2 * a * z / (1 + z) ** 2 == 2 * a * z - z * z, "F(z) = R(z)")
        pay = table_from_words(common(a))
        p = [z / (1 + z)] * 3
        # value of the stationary profile: terminal law over coalitions
        alive = Fr(1)
        val = [Fr(0)] * 3
        for bits in product((0, 1), repeat=3):
            S = frozenset(i for i in range(3) if bits[i])
            w = Fr(1)
            for i in range(3):
                w *= p[i] if bits[i] else 1 - p[i]
            if S:
                for i in range(3):
                    val[i] += w * pay[S][i]
            else:
                alive = w
        v = [x / (1 - alive) for x in val]
        for i in range(3):
            qv, wv, none = stage(pay, p, i)
            check(qv == v[i], "Quit value = value")
            check(wv + none * v[i] == v[i], "Wait value = value")
            check(none < 1, "opponents absorb")
        print(f"  z = {z}: a = {a}, value {v[0]}, Quit and Wait both exact")
    # uniqueness: h(z) = z + 1/(z+2) increasing from 1/2
    check(all(Fr(m + 1, 50) + 1 / (Fr(m + 1, 50) + 2) > Fr(m, 50) + 1 / (Fr(m, 50) + 2) for m in range(0, 2000)),
          "z + 1/(z+2) increasing on grid")
    check(Fr(0) + 1 / Fr(2) == Fr(1, 2), "h(0) = 1/2")


# ---------- generic periodic singleton calendars ----------

def periodic_solve(g, s):
    """v_k = g_k + s_k v_{k+1} (indices mod n); returns all v_k."""
    n = len(g)
    alpha, beta = Fr(0), Fr(1)
    for k in range(n):  # v_0 = alpha + beta v_0
        alpha += beta * g[k]
        beta *= s[k]
    if beta >= 1:
        raise ArithmeticError("unfunded")
    v = [None] * n
    v[0] = alpha / (1 - beta)
    # backward from v_0 = v_n
    nxt = v[0]
    for k in range(n - 1, -1, -1):
        cur = g[k] + s[k] * nxt
        v[k] = cur
        nxt = cur
    check(v[0] == alpha / (1 - beta), "periodic closure")
    return v


def chart_values(chart, Msing, joins, i):
    """chart: list of (actor, hazard).  Returns truthful values and optimal
    deviation values of player i at every date (policy iteration)."""
    n = len(chart)
    # truthful
    g, s = [], []
    for x, h in chart:
        if x == i:
            g.append(Fr(0))      # own singleton (normalized) 0
            s.append(1 - h)
        else:
            g.append(h * Msing[i][x])
            s.append(1 - h)
    truth = periodic_solve(g, s)
    # deviation: wait (actor i keeps silent) or quit
    gw, sw, qv = [], [], []
    for x, h in chart:
        if x == i:
            gw.append(Fr(0)); sw.append(Fr(1)); qv.append(Fr(0))
        else:
            gw.append(h * Msing[i][x]); sw.append(1 - h); qv.append(h * joins[(i, x)])
    stop = [False] * n          # start from "never quit" (funded by the opponents)
    while True:
        gg = [qv[k] if stop[k] else gw[k] for k in range(n)]
        ss = [Fr(0) if stop[k] else sw[k] for k in range(n)]
        if all(stop):
            val = qv[:]
        else:
            val = periodic_solve(gg, ss)
        new = []
        for k in range(n):
            cont = gw[k] + sw[k] * val[(k + 1) % n]
            # switch only on strict improvement (no cycling on ties)
            new.append(True if qv[k] > cont else False if qv[k] < cont else stop[k])
        if new == stop:
            break
        stop = new
    # verify Bellman optimality everywhere (with funding this certifies optimality)
    for k in range(n):
        check(val[k] == max(qv[k], gw[k] + sw[k] * val[(k + 1) % n]), "Bellman optimality")
    return truth, val


def part_E():
    print("== E: three-phase approximation in the critical game")
    cases = [("neutral", common(0)),
             ("negative ordered unequal", {(i, j): -Fr(k, 24) for k, (i, j) in
                                           enumerate([(i, j) for i in range(3) for j in range(3) if i != j], 1)}),
             ("positive critical a=1/4", common(Fr(1, 4))),
             ("positive a=1/10", common(Fr(1, 10))),
             ("stationary side a=9/20", common(Fr(9, 20)))]
    earlier = {("neutral", Fr(1, 100)): Fr(199, 29701),
               ("negative ordered unequal", Fr(1, 100)): Fr(209099, 35641200),
               ("positive critical a=1/4", Fr(1, 100)): Fr(109301, 11880400),
               ("neutral", Fr(1, 10000)): Fr(19999, 299970001),
               ("negative ordered unequal", Fr(1, 10000)): Fr(2099909999, 35996400120000),
               ("positive critical a=1/4", Fr(1, 10000)): Fr(1099930001, 11998800040000)}
    for order in [(0, 1, 2), (0, 2, 1)]:
        for delta in [Fr(1, 100), Fr(1, 10000), Fr(1, 10 ** 6)]:
            for name, joins in cases:
                chart = [(x, delta) for x in order]
                pos = max([Fr(0)] + list(joins.values()))
                worst = Fr(0)
                for i in range(3):
                    truth, best = chart_values(chart, SING, joins, i)
                    for k in range(3):
                        check(abs(truth[k]) <= delta, "honest |value| <= delta")
                        G = best[k] - truth[k]
                        check(0 <= G <= (2 + pos) * delta, "regret <= (2+max(0,r)) delta")
                        worst = max(worst, G)
                tag = ""
                if order == (0, 1, 2) and (name, delta) in earlier:
                    check(worst == earlier[(name, delta)], "equals check_critical_game.py")
                    tag = "  (= check_critical_game.py)"
                print(f"  order {order} delta {delta} {name}: max regret {worst} ~ {float(worst):.3e}{tag}")


# ---------- F: the open set of Section 8 ----------

def part_F():
    print("== F: open set of Section 8")
    rho = Fr(9, 1000)
    rad = 2 * rho
    check(rad == Fr(18, 1000), ".018")
    check(Fr(4, 100) - 2 * rad == Fr(4, 1000), ".04 - .036 = .004")
    check((Fr(105, 100) + Fr(1, 10)) / (Fr(95, 100) - Fr(1, 10)) == Fr(23, 17), "1.15/.85 = 23/17")
    check(Fr(95, 100) - Fr(1, 10) == Fr(85, 100) and Fr(105, 100) + Fr(1, 10) == Fr(115, 100), ".85 and 1.15")
    check(Fr(8, 10) - Fr(2, 10) * (1 + Fr(23, 17)) == Fr(28, 85), "28/85")
    check(Fr(102, 100) - Fr(5, 100) == Fr(97, 100) and Fr(98, 100) + Fr(5, 100) == Fr(103, 100), ".97 and 1.03")
    check(Fr(97, 100) + rad == Fr(988, 1000) and Fr(103, 100) - rad == Fr(1012, 1000), "unused bounds .988 and 1.012")
    check((Fr(1012, 1000) / Fr(988, 1000)) ** 3 > 1, "unused bound: cube of 1.012/.988 exceeds 1")
    # center: hazards 2/51, values 1/25, regret 1/[10(49L+2)]
    f, d = Fr(51, 50), Fr(49, 50)
    u = 1 / (1 - d / f)  # fixed point of u = 1 + (d/f) u
    check(1 / u == Fr(2, 51), "center hazard 2/51")
    check(f * Fr(2, 51) == Fr(1, 25), "favorable-phase value 1/25")
    rng = random.Random(1211)
    order = (0, 2, 1)
    worst_ratio = Fr(0)
    ntab = 0
    for trial in range(60):
        def e():
            c = rng.random()
            if trial < 10:
                return rho if c < 0.5 else -rho   # corners of the cube
            return Fr(rng.randint(-9000, 9000), 10 ** 6)
        own = [e() for _ in range(3)]
        Mraw = [[Fr(0)] * 3 for _ in range(3)]
        joins_raw, triple_raw, passive_raw, never_raw = {}, [], {}, []
        for i in range(3):
            for q in range(3):
                if q == i:
                    Mraw[i][q] = own[i]
                else:
                    Mraw[i][q] = (Fr(102, 100) if SING[i][q] == 1 else -Fr(98, 100)) + e()
            for q in range(3):
                if q != i:
                    joins_raw[(i, q)] = Fr(5, 100) + e()
            triple_raw.append(Fr(5, 100) + e())
            never_raw.append(-1 + e())
        for i in range(3):
            passive_raw[i] = 1 + e()   # one passive pair per recipient
        # normalize
        Mn = [[Mraw[i][q] - own[i] for q in range(3)] for i in range(3)]
        jn = {k: v - own[k[0]] for k, v in joins_raw.items()}
        tn = [triple_raw[i] - own[i] for i in range(3)]
        pn = [passive_raw[i] - own[i] for i in range(3)]
        nn = [never_raw[i] - own[i] for i in range(3)]
        for i in range(3):
            for q in range(3):
                if q != i:
                    if SING[i][q] == 1:
                        check(Fr(95, 100) < Mn[i][q] < Fr(105, 100), "favorable in (.95,1.05)")
                    else:
                        check(-Fr(105, 100) < Mn[i][q] < -Fr(95, 100), "harmful in (-1.05,-.95)")
            check(0 < tn[i] < Fr(1, 10) and pn[i] > Fr(9, 10) and nn[i] < 0, "triple, passive, Never")
        for k, v in jn.items():
            check(0 < v < Fr(1, 10), "own pair in (0,.1)")
        for q in range(3):
            check(sum(Mn[i][q] for i in range(3) if i != q) >= Fr(4, 1000), "column sum >= .004")
        # f_i, d_i by recipient
        fr = [Mn[i][[q for q in range(3) if SING[i][q] == 1][0]] for i in range(3)]
        dr = [-Mn[i][[q for q in range(3) if SING[i][q] == -1][0]] for i in range(3)]
        check(fr[0] * fr[1] * fr[2] > dr[0] * dr[1] * dr[2], "prod f > prod d")
        # hazards per phase: phase k actor order[k]; recipient i's next phase is harmful, then favorable
        # solve h by fixed-point composition of u_{next} = 1 + (d_i/f_i) u_{nextnext}
        pos = {x: k for k, x in enumerate(order)}
        # unknown u by phase index; equation for each recipient i: phase pos[i]+1 and +2
        # u[k1] = 1 + (d_i/f_i) u[k2]; compose along the three-cycle
        coef = {}
        for i in range(3):
            k1, k2 = (pos[i] + 1) % 3, (pos[i] + 2) % 3
            coef[k1] = (k2, dr[i] / fr[i])
        # u[0] = 1 + c0 u[k], ... solve linear system by composition
        k = 0
        alpha, beta = Fr(0), Fr(1)
        for _ in range(3):
            k2, c = coef[k]
            alpha, beta = alpha + beta, beta * c
            k = k2
        check(k == 0 and beta < 1, "composition slope < 1")
        uu = [None] * 3
        uu[0] = alpha / (1 - beta)
        k = 0
        for _ in range(2):
            k2, c = coef[k]
            uu[k2] = (uu[k] - 1) / c
            k = k2
        check(all(x > 1 for x in uu), "every u > 1")
        for kk in range(3):
            k2, c = coef[kk]
            check(uu[kk] == 1 + c * uu[k2], "u equations")
        h = [1 / x for x in uu]
        for Ls in [(1, 1, 1), (2, 5, 3), (7, 1, 4)]:
            chart = []
            for kk, x in enumerate(order):
                L = Ls[kk]
                for jj in range(1, L + 1):
                    chart.append((x, (h[kk] / L) / (1 - (jj - 1) * h[kk] / L)))
            # telescoping survival
            idx = 0
            for kk in range(3):
                surv = Fr(1)
                for jj in range(Ls[kk]):
                    surv *= 1 - chart[idx][1]
                    idx += 1
                check(surv == 1 - h[kk], "telescoping survival")
            delta = max(hz for _, hz in chart)
            amax = max(jn.values())
            for i in range(3):
                truth, best = chart_values(chart, Mn, jn, i)
                for kk, (x, hz) in enumerate(chart):
                    check(truth[kk] >= 0, "truthful value >= 0")
                    if x == i:
                        check(truth[kk] == 0, "actor value zero in its own phase")
                    G = best[kk] - truth[kk]
                    check(0 <= G <= delta * amax, "regret <= delta max a_ij")
                    if delta * amax > 0:
                        worst_ratio = max(worst_ratio, G / (delta * amax))
                # value zero at start of the phase after its own
                start_next = sum(Ls[:(pos[i] + 1) % 3]) if (pos[i] + 1) % 3 else 0
                check(truth[start_next] == 0, "value zero at the following phase")
            ntab += 1
    print(f"  60 random tables in the closed raw cube of radius 9/1000 (10 at corners), 3 subdivisions each:")
    print(f"  hypotheses strict, prod f > prod d, unique u > 1, zero actor values, regret <= delta * max a_ij;")
    print(f"  largest regret / (delta max a_ij) = {worst_ratio} ~ {float(worst_ratio):.4f}")
    # center charts, compare with the exact maxima of check_open_payoff_set.py
    Mc = [[Fr(0) if i == q else (Fr(51, 50) if SING[i][q] == 1 else -Fr(49, 50)) for q in range(3)] for i in range(3)]
    jc = common(Fr(1, 20))
    pk = {1: Fr(1, 510), 8: Fr(1, 4080), 128: Fr(1, 65280)}
    for L in (1, 8, 128):
        chart = [(x, Fr(2, 51 * L - 2 * (jj - 1))) for x in order for jj in range(1, L + 1)]
        worst = Fr(0)
        for i in range(3):
            truth, best = chart_values(chart, Mc, jc, i)
            worst = max(worst, max(b - t for b, t in zip(best, truth)))
        bound = Fr(1, 10 * (49 * L + 2))
        check(worst <= bound, "center regret <= 1/[10(49L+2)]")
        check(worst == pk[L], "equals check_open_payoff_set.py")
        print(f"  center L = {L}: max all-phase regret {worst} (check_open_payoff_set.py: {pk[L]}), bound 1/[10(49L+2)] = {bound}")
    # sampled drift inequality on random tables and random odds with all X_i >= 0
    kept = 0
    for _ in range(20000):
        a_ = {(i, j): Fr(rng.randint(1, 999), 10000) for i in range(3) for j in range(3) if i != j}
        s_ = [Fr(rng.randint(1, 999), 10000) for _ in range(3)]
        t_ = [Fr(9, 10) + Fr(rng.randint(1, 1000), 10000) for _ in range(3)]
        Mm = [[Fr(0)] * 3 for _ in range(3)]
        for q in range(3):
            fav = [i for i in range(3) if SING[i][q] == 1][0]
            har = [i for i in range(3) if SING[i][q] == -1][0]
            Mm[fav][q] = Fr(95, 100) + Fr(rng.randint(1, 999), 10000)
            Mm[har][q] = -Fr(95, 100) - Fr(rng.randint(1, 999), 10000)
        c = min(sum(Mm[i][q] for i in range(3)) for q in range(3))
        if c <= 0:
            continue
        base = Fr(rng.randint(1, 10 ** 5), 10 ** 6) * rng.choice([1, Fr(1, 10), Fr(1, 100)])
        z = [base * (1 + Fr(rng.randint(-500, 500), 10 ** 4)) for _ in range(3)]
        X, Q = [], []
        for i in range(3):
            j, k = [h for h in range(3) if h != i]
            Ai = a_[(i, j)] * z[j] + a_[(i, k)] * z[k]
            Di = (1 + z[j]) * (1 + z[k])
            Q.append((Ai + s_[i] * z[j] * z[k]) / Di)
            X.append(Ai + (s_[i] - t_[i]) * z[j] * z[k] - sum(Mm[i][h] * z[h] for h in range(3)))
        if min(X) < 0:
            continue
        kept += 1
        H = sum(z)
        pairs = z[0] * z[1] + z[0] * z[2] + z[1] * z[2]
        check(sum(x * x for x in z) <= Fr(23, 17) * pairs, "sum z^2 <= (23/17) sum pairs")
        check(sum(X) - sum(Q) <= -c * H - Fr(28, 85) * pairs, "drift inequality")
    print(f"  drift inequality sum(X_i - Q_i) <= -cH - (28/85) sum z_i z_j holds on {kept} sampled feasible points")


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 1000000
    part_A()
    part_B()
    part_C(steps)
    part_D()
    part_E()
    part_F()
    if FAILS:
        print("FAILED checks:", len(FAILS), sorted(set(FAILS)))
        sys.exit(1)
    print("PASS: all exact checks of parts A to F hold.")


if __name__ == "__main__":
    main()
