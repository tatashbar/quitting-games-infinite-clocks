# Programs for the paper on exact equilibrium and infinite clocks in three-player quitting games

This folder contains the programs for the finite computations behind the paper "Exact Equilibrium and
Infinite Clocks in Three-Player Quitting Games". The theorems rest on the written proofs; the programs
check the payoff identities, the constants and explicit examples of the paper, and finitely many
parameter values. The output of each program, as printed by the command given below, is in the subfolder
`outputs`, in the file `outputs/<name>.txt`; the first line of each output file is the command.

## Requirements and how to run

- Python 3.11.0 was used for the saved outputs; any Python 3.8 or later should do. All programs use only
  the standard library (`fractions`, `itertools`, `math`, `json`, `random`, `sys`). No program reads the
  network, reads or writes a file; everything is printed to the screen. `random` is used only by
  `check_clocks_independently.py`, with fixed seeds, so its output is the same at every run.
- Run every command from this folder. The arithmetic is exact: every payoff, probability, value and regret
  is a Python `Fraction` or an integer, and every test is an exact comparison. Decimal numbers in the output
  of `check_clocks_independently.py` are short summaries of exact quantities and are not used in any test.
- Each program stops with an error (or prints `FAIL` lines and exits with status 1) if a check does not
  hold.
- The times below are those of one core of a personal computer. No program prints its run time.
- Players are numbered 0, 1, 2. The singleton matrix has recipient rows and quitter columns, as in the
  paper: quitter 0 favors player 2 and harms player 1, and so on cyclically.

## check_critical_game.py

For the game of Theorem 1 the program builds the eight terminal payoffs and checks, exactly: the payoff
table and the sign convention of the pair payoffs; the Quit numerator a(z_j + z_k) and the continuation
X_i = a(z_j + z_k) - (Mz)_i - z_j z_k of equations (6.1) and (6.2) as polynomial identities in (a, z_0, z_1, z_2); the
difference formula for Q_i - Q_j (in the equivalent form with denominators cleared); the centering
identity for PX; M^T M = 3I - J and the antisymmetry of M; the cleared gap
2az - R(z)(1+z)^2 = z^2((1-4a) + (2-2a)z + z^2) and the derivative of F; the constants r = 5/3 and 49/50 at
a = 1/4 and (1 + 49/75)^2 < 3, that is c = sqrt(3) - 49/75 > 1; the margin (1-b) - (2b + b^2) = 3/16 at
b = 1/4 used in part 1. It checks the stationary equilibrium of part 3 at z = 1/2 (a = 9/20, quit
probability 1/3, value 1/5): both actions give the value. It encloses the decreasing odds of part 2 from
z_0 = a/2 for 64 steps at a = 1/10 and a = 1/4 (exact bisection on a grid of 2^-100), and checks the leading
decrement coefficient 3 at both values (for a = 1/10 this is (1-4a)/(2a), with odds constant
2a/(1-4a) = 1/3; for a = 1/4 the increment of 1/z_t^2 is 6) at z = 10^-8 within 10^-4. Finally, for the
three-phase singleton calendar with hazard delta (delta = 1/100 and 1/10000) and three pair-payoff choices
(neutral, unequal negative pair payoffs -k/24, and a = 1/4), it computes the exact largest regret over all
phases and all stopping rules, checks that it is at most (2 + max(0, r)) delta, and that joint exit has
probability zero. It does not prove the infinite-horizon statements (nonexistence, symmetry, the
asymptotic rates, the finite-clock bound). Command: `python3 check_critical_game.py`. Output: one JSON
object (keys sorted) containing `"status": "PASS"`; the last line printed is `}`. Run time: 1.7 s.

## check_open_payoff_set.py

For Theorem 2 (Section 8) the program checks, exactly: the normalized intervals obtained from the raw cube
of radius 9/1000 about the center table (radius 9/500 after subtracting the own singleton payoff), and that
they lie strictly inside the intervals of the theorem; the smallest singleton column sum 1/250 (= .004);
the odds ratio 23/17 and the drift coefficient 28/85 of Lemma 8.2; two further bounds,
247/250 and -253/250 (ratio 253/247, whose cube exceeds 1), which are printed but not used in the paper. At the center table it builds the three-phase
calendar with hazard 2/51 in the order 0, 2, 1, subdivides each phase into L = 1, 8, 128 dates with hazards
2/(51L - 2(j-1)), checks that the survival over a phase is unchanged, that the values at the phase
endpoints are unchanged (0, 0 and 1/25), and computes the exact largest regret over all phases and all
stopping rules: 1/510, 1/4080 and 1/65280, each at most 1/[10(49L + 2)]. Joint exit has probability zero.
It does not prove the nonexistence statement, and it computes the approximation only at the center table.
Command: `python3 check_open_payoff_set.py`. Output: one JSON object with `"status": "PASS"`; the last line printed is `}`.
Run time: 1.1 s.

## check_clocks_independently.py

A second computation, written separately from the two programs above, with different methods. It builds
the payoff table from the words of Definition 3.1 and computes stage values directly from the hazards.

- Part A: the stage formulas for Q_i and X_i, the difference formula for Q_i - Q_j in the form of the
  paper, the bound |Q_i - Q_j| <= a|z_i - z_j|, the centering identity for PX, the projection identity
  ||Pw||^2 = (1/3) sum (w_i - w_j)^2, ||Mv||^2 = 3||v||^2 on the zero-sum plane, and the norm inequality
  (6.7) at the grid points with z <= 49/50; the identity sum_i p_i C_i = 3 p_1 p_2 p_3 of the neutral case;
  the two pair identities and the pair sum of the negative case. Each identity has degree at most 1 or 2 in
  each variable after clearing denominators, and it is checked on a grid with more points per variable,
  which proves it.
- Part B: r = 5/3 and 49/50 at a = 1/4, 1 + a - (1-a) r^-2 increasing in a, 49/75, c > 1, the margin 3/16;
  on randomly sampled odds with all X_i >= 0 it checks z_f <= r z_h, z_f/z_h >= r^-2 and max z <= 49/50
  (a test on samples, not a proof).
- Part C: the odds recursion F(z_{t+1}) = R(z_t) solved by the closed form
  z_{t+1} = c/((a - c) + sqrt(a^2 - 2ac)), c = R(z_t), with integer square roots and an enclosure of width
  about 10^-62 kept for 10^6 steps from z_0 = a/2, for a = 1/10, 1/8, 1/5, 6/25 and 1/4. It prints
  t z_t (1-4a)/(2a) and the mean increment of 1/z_t (for a = 1/4: 6t z_t^2 and the mean increment of
  1/z_t^2) at several t, and checks that its enclosure at t = 64 meets the one of `check_critical_game.py`.
  A finite run cannot prove a limit; the printed ratios approach 1 and the increments approach
  (1-4a)/(2a) (respectively 6) as stated in Theorem 1.
- Part D: stationary exact equilibria of part 3 of Theorem 1 for z = 1/10, 1/2, 1, 3, 10.
- Part E: the three-phase approximation in both calendar orders, for delta = 1/100, 1/10000, 1/1000000 and
  five pair-payoff choices, with optimal stopping found by exact policy iteration and then verified by the
  Bellman equation at every phase; the values agree with `check_critical_game.py` where both compute.
- Part F: the constants of Section 8; 60 random rational tables in the closed raw cube (10 of them at
  corners), for which it checks the hypotheses of Theorem 2, solves the cyclic equations for the phase
  hazards, subdivides the phases (three choices of the numbers of dates), and checks zero values of the
  active player, nonnegative values, and all-phase regret at most delta max a_ij; the center values of
  `check_open_payoff_set.py`; and the drift inequality of Lemma 8.2(ii) on randomly sampled feasible odds (a
  test on samples, not a proof).

Command: `python3 check_clocks_independently.py` (optional argument: the number of steps of Part C,
default 1000000). Expected last line: `PASS: all exact checks of parts A to F hold.` Run time: two to five minutes, depending on the computer
(about 7 s with the argument 2000).

## What the programs do not show

The nonexistence statements (part 1 of Theorem 1 and Theorem 2), the support and symmetry arguments of
Sections 4 to 6, the asymptotic rates as limits, the impossibility of a finite homogeneous implementation
(Proposition 6.11), and the approximation results for every parameter value rest on the written proofs only.
The programs check identities, constants and finitely many explicit cases.
