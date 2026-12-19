"""Lab 5 (part 2) - Tracking MULTIPLE indistinguishable agents with a PARTICLE FILTER and a KALMAN FILTER
(tkinter + matplotlib + numpy only).

Run GUI:        python multi_agent_pf_kf.py
Run self-test:  python multi_agent_pf_kf.py --test        (headless: accuracies + the limits of both filters)

GOAL (lab sheet): path accuracy >= 90 % for  i) the MAXIMUM ENVIRONMENT (grid)  ii) the MAXIMUM NUMBER OF AGENTS
iii) the MAXIMUM NOISE (sensor, movement).   MAJOR CONSTRAINTS: paths MUST overlap / intersect, number of particles limited.

WORLD
  * Grid R x C with FIXED (static) obstacles: 25 - 30 % of the cells (a random maze whose free cells form one connected region,
    or the 4x16 lab maze).  A map never changes during a run.
  * K agents; each knows its own start and goal and drives to the goal with a shortest-path planner (closed loop, E/N/W/S,
    STAY at the goal).
  * Motion noise eps_m: commanded neighbour with prob 1-eps_m, the rest shared equally by the other free neighbours.
  * Sensors (one reading per agent per step, no data loss):  'pos' noisy (row, col) + N(0, sigma^2);  'bits' 4-bit wall reading.
  * DATA ASSOCIATION: the K readings of a step arrive as K SLOTS e_1..e_K in random order; the tracker does not know which slot
    belongs to which agent.  The GUI shows the evidence: association log, readings-to-track lines, association accuracy curve.
TRACKERS
  * Particle filter (PF): 'joint' (all K! associations, K <= 4) or 'factored' (one particle set per agent, soft association
    + Hungarian).  Optional fixed-lag smoothing: the estimate for time t is read from the ancestry of the best particle at t+lag.
  * Kalman filter (KF): constant-velocity filter per agent, Hungarian (GNN) association, optional fixed-lag RTS smoothing.
METRIC: path accuracy = sum(match_t) / path length, measured until each agent reaches its goal; best one-to-one matching of
    tracks to agents (same for both filters).
"""
import sys
import time
import threading
import queue
import warnings
from collections import deque
from itertools import permutations
import numpy as np
import tkinter as tk
from tkinter import ttk
import matplotlib
try:
    matplotlib.use("TkAgg")
except Exception:
    pass
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Rectangle, Ellipse

# ============================================================ grid
DIRS = [(0, 1), (-1, 0), (0, -1), (1, 0)]                  # command / bit k  <->  E, N, W, S
STAY, NOCMD = 4, 5
LAB_MAZE = ["0000100000100010",
            "1100101101010111",
            "1000101100000110",
            "0010001000010000"]                              # 1 = obstacle (the 4x16 maze of part 1)
LAB_CASES = {"Lab maze 4x16 - case 2 (overlapping)": ([(3, 15), (0, 0)], [(3, 3), (2, 10)]),
             "Lab maze 4x16 - case 3 (close start/goals)": ([(3, 13), (2, 12)], [(3, 5), (3, 3)])}
RANDOM_CASE = "Random grid (intersecting paths)"
OBST_LO, OBST_HI = 0.25, 0.30                                # obstacle fraction of every random map
PC = np.array([0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4])
_cm = colormaps["tab20"]
COLORS = [_cm(i) for i in list(range(0, 20, 2)) + list(range(1, 20, 2))]


def letter(j):
    return chr(65 + j) if j < 26 else str(j)


class Grid:
    """Free cells are numbered row-major 0..S-1.  NB[i, k] = neighbour of cell i in direction k (E N W S) or -1."""

    def __init__(s, maze):
        s.maze = np.array([[1 if ch == "1" else 0 for ch in row] for row in maze], np.uint8) if isinstance(maze[0], str) else np.asarray(maze, np.uint8)
        s.R, s.C = s.maze.shape
        free = np.argwhere(s.maze == 0)
        s.S = len(free); s.ROW = free[:, 0]; s.COL = free[:, 1]
        s.idx = -np.ones((s.R, s.C), int); s.idx[s.ROW, s.COL] = np.arange(s.S)
        pad = np.pad(s.idx, 1, constant_values=-1)
        s.NB = np.stack([pad[1 + s.ROW + dr, 1 + s.COL + dc] for dr, dc in DIRS], 1)
        s.nbl = s.NB.tolist()
        s.TMASK = ((s.NB < 0).astype(int) * (1 << np.arange(4))).sum(1)
        s.obst = 1.0 - s.S / (s.R * s.C)                      # real obstacle fraction


def largest_component(free):
    R, C = free.shape; seen = np.zeros((R, C), bool); best = []
    for r in range(R):
        for c in range(C):
            if free[r, c] and not seen[r, c]:
                comp = []; dq = deque([(r, c)]); seen[r, c] = True
                while dq:
                    a, b = dq.popleft(); comp.append((a, b))
                    for dr, dc in DIRS:
                        x, y = a + dr, b + dc
                        if 0 <= x < R and 0 <= y < C and free[x, y] and not seen[x, y]:
                            seen[x, y] = True; dq.append((x, y))
                if len(comp) > len(best): best = comp
    out = np.ones((R, C), np.uint8)
    for a, b in best: out[a, b] = 0
    return out


def random_grid(R, C, rng, lo=OBST_LO, hi=OBST_HI):
    """Random FIXED obstacle map with 25-30 % obstacles (after keeping only the largest connected free region, so every
    start can reach every goal).  The raw density is adapted until the final fraction lies in [lo, hi]."""
    d = 0.22; best = None; mid = 0.5 * (lo + hi)
    for _ in range(80):
        m = largest_component(rng.random((R, C)) >= d); frac = float(m.mean())
        if best is None or abs(frac - mid) < abs(best[0] - mid): best = (frac, m)
        if lo <= frac <= hi: break
        d = min(max(d + (-0.01 if frac > hi else 0.01), 0.05), 0.4)
    return Grid(best[1])


def dist_field(g, goal):
    d = np.full(g.S, -1, int); d[goal] = 0; dq = deque([goal])
    while dq:
        i = dq.popleft()
        for j in g.nbl[i]:
            if j >= 0 and d[j] < 0: d[j] = d[i] + 1; dq.append(j)
    return d


def plan_path(g, dist, start):
    path = [start]; i = start
    while dist[i] > 0:
        i = min((dist[j], k, j) for k, j in enumerate(g.nbl[i]) if j >= 0)[2]; path.append(i)
    return path


def commands(g, dist, cells, goals):
    K = len(cells); nb = g.NB[cells]
    dv = np.where(nb >= 0, dist[np.arange(K)[:, None], np.maximum(nb, 0)], 10 ** 9)
    return np.where(cells == goals, STAY, dv.argmin(1))


def move(g, cells, u, eps, rng):
    """Motion model for many cells at once: commanded neighbour 1-eps, the others eps/(n-1); n = 1 -> 1; STAY stays;
    NOCMD (command unknown) -> uniform over the free neighbours."""
    cells = np.asarray(cells); u = np.broadcast_to(u, cells.shape)
    nb = g.NB[cells]; valid = nb >= 0; n = valid.sum(1)
    isc = valid & (np.arange(4)[None, :] == u[:, None]); hasc = isc.any(1)
    other = np.where(n > 1, eps / np.maximum(n - 1, 1), 1.0)
    p = np.where(isc, 1 - eps, other[:, None]) * valid
    p = np.where((n == 1)[:, None], valid * 1.0, p)
    p = np.where((~hasc & (n > 1))[:, None], valid / np.maximum(n, 1)[:, None], p)
    cum = np.cumsum(p, 1); r = (1.0 - rng.random(len(cells)))[:, None] * cum[:, -1:]
    k = np.minimum((r > cum).sum(1), 3)
    new = nb[np.arange(len(cells)), k]
    return np.where((u == STAY) | (n == 0), cells, new)


# ============================================================ sensors
class Sensor:
    def __init__(s, kind, level):
        s.kind, s.level = kind, float(level)                     # 'pos': sigma (cells)   'bits': Es

    def measure(s, g, X, rng):
        if s.kind == "pos":
            Z = np.stack([g.ROW[X], g.COL[X]], -1).astype(float) + rng.normal(0, s.level, X.shape + (2,))
            return Z.transpose(1, 0, 2)
        flips = (rng.random(X.shape + (4,)) < s.level).astype(int) @ np.array([1, 2, 4, 8])
        return (g.TMASK[X] ^ flips).T

    def loglik(s, g, z):
        if s.kind == "pos":
            d2 = (g.ROW[None, :] - z[:, 0:1]) ** 2 + (g.COL[None, :] - z[:, 1:2]) ** 2
            return np.maximum(-d2 / (2 * s.level ** 2), -30.0)
        d = PC[np.asarray(z)[:, None] ^ g.TMASK[None, :]]
        return d * np.log(s.level) + (4 - d) * np.log(1 - s.level)


# ============================================================ scenario and simulation
def balanced_perms(K, n, rng):
    if K <= 4:
        allp = np.array(list(permutations(range(K)))); reps = -(-n // len(allp))
        arr = np.tile(allp, (reps, 1)); rng.shuffle(arr); return arr[:n]
    return np.array([rng.permutation(K) for _ in range(n)])


def make_scenario(g, K, rng, force=True, tries=300, encounter=True):
    """Random starts / goals.  force=True: every planned path must intersect the path of another agent AND two agents must come
    within one cell of each other at the same time (the major constraint of the lab sheet)."""
    span = g.R + g.C; dmin = max(4, int(0.25 * span)); dmax = max(dmin + 2, int(0.85 * span))
    pool = [int(x) for x in rng.choice(g.S, min(g.S, 3 * K + 3), replace=False)]
    fields = {gl: dist_field(g, gl) for gl in pool}
    cands = {gl: np.flatnonzero((f >= dmin) & (f <= dmax)) for gl, f in fields.items()}
    if sum(len(v) > 0 for v in cands.values()) < K:
        cands = {gl: np.flatnonzero(f >= 1) for gl, f in fields.items()}
    pool = [gl for gl in pool if len(cands[gl])]
    best, bscore = None, (-1, -1, -1)
    for _ in range(tries if force else 1):
        goals = [int(x) for x in rng.choice(pool, K, replace=False)]
        starts = [int(rng.choice(cands[gl])) for gl in goals]
        if len(set(starts)) < K: continue
        paths = [plan_path(g, fields[gl], st) for gl, st in zip(goals, starts)]
        cnt = {}
        for p in paths:
            for c in set(p): cnt[c] = cnt.get(c, 0) + 1
        inter = [any(cnt[c] > 1 for c in set(p)) for p in paths]
        L = max(len(p) for p in paths); P = np.array([p + [p[-1]] * (L - len(p)) for p in paths])
        r, c = g.ROW[P], g.COL[P]; enc = False
        for a in range(K):
            for b in range(a + 1, K):
                if ((np.abs(r[a] - r[b]) + np.abs(c[a] - c[b])) <= 1).any(): enc = True
        score = (all(inter), enc, sum(inter))
        if score > bscore: best, bscore = (starts, goals, paths), score
        if not force or (score[0] and (score[1] or not encounter)): break
    starts, goals, paths = best
    return dict(starts=starts, goals=goals, planned=paths, all_intersect=bool(bscore[0]), encounter=bool(bscore[1]))


def simulate(g, starts, goals, eps, sensor, Tmax, rng):
    K = len(starts); goals = np.array(goals); dist = np.array([dist_field(g, int(gl)) for gl in goals])
    X = [np.array(starts)]; U = []; arr = np.where(X[0] == goals, 0, -1)
    while len(U) < Tmax and (arr < 0).any():
        c = commands(g, dist, X[-1], goals); U.append(c)
        nx = move(g, X[-1], c, eps, rng); X.append(nx)
        arr = np.where((arr < 0) & (nx == goals), len(U), arr)
    T = len(U); arr = np.where(arr < 0, T, arr); X = np.array(X).T
    Zagent = sensor.measure(g, X, rng); perm = balanced_perms(K, T + 1, rng)
    Z = Zagent[np.arange(T + 1)[:, None], perm]
    return dict(K=K, T=T, X=X, U=np.array(U).reshape(T, K), arr=arr, perm=perm, slot=np.argsort(perm, 1), Z=Z,
                goals=goals, starts=np.array(starts), dist=dist)


# ============================================================ helpers: Hungarian, resampling
def hungarian(cost):
    a = np.asarray(cost, float).tolist(); n = len(a); INF = 1e18
    u = [0.0] * (n + 1); v = [0.0] * (n + 1); p = [0] * (n + 1); way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i; j0 = 0; minv = [INF] * (n + 1); used = [False] * (n + 1)
        while True:
            used[j0] = True; i0 = p[j0]; delta = INF; j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = a[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]: minv[j] = cur; way[j] = j0
                    if minv[j] < delta: delta = minv[j]; j1 = j
            for j in range(n + 1):
                if used[j]: u[p[j]] += delta; v[j] -= delta
                else: minv[j] -= delta
            j0 = j1
            if p[j0] == 0: break
        while True:
            j1 = way[j0]; p[j0] = p[j1]; j0 = j1
            if j0 == 0: break
    ans = [0] * n
    for j in range(1, n + 1): ans[p[j] - 1] = j - 1
    return np.array(ans)


def systematic(w, rng):
    N = len(w); cs = np.cumsum(w); cs /= cs[-1]
    return np.minimum(np.searchsorted(cs, (rng.random() + np.arange(N)) / N), N - 1)


def sinkhorn(L, iters=30):
    a = np.log(L + 1e-300)
    for _ in range(iters):
        a = a - np.logaddexp.reduce(a, 1, keepdims=True); a = a - np.logaddexp.reduce(a, 0, keepdims=True)
    return np.exp(a)


JOINT_MAX_K = 4
_PERMS = {}


def perms_of(K):
    if K not in _PERMS: _PERMS[K] = np.array(list(permutations(range(K))))
    return _PERMS[K]


# ============================================================ particle filter
def run_pf(g, sensor, world, N, eps_a, use_u, mode, rng, keep=True, soft=True, lag=0):
    """Particle filter over K agents with unknown data association.  X: (N, K) cells.
    joint:    one weight per particle = sum over all K! associations of prod_j P(e_slot(j) | x_j)
    factored: one particle set per agent; association by Hungarian on the predictive likelihood.
    lag > 0:  fixed-lag smoothing - the estimate for t is the ancestor (at t) of the best particle at t+lag."""
    K, T, S = world["K"], world["T"], g.S; Z = world["Z"]; U = world["U"]
    keep = keep or lag > 0
    joint = (mode == "joint") and K <= JOINT_MAX_K; AR = np.arange(K); perms = perms_of(K) if joint else None
    X = rng.integers(0, S, (N, K)); w = np.full(N, 1.0 / N) if joint else np.full((N, K), 1.0 / N)
    est = np.zeros((K, T + 1), int); assoc = np.zeros((T + 1, K), int)
    if keep:
        Xh = np.zeros((T + 1, N, K), np.int32); Ph = np.zeros((T + 1, N) if joint else (T + 1, N, K), np.int32)
        H = np.zeros((T + 1, K, S), np.float32); best = np.zeros((T + 1, K), int)
    nxt = np.tile(np.arange(N)[:, None], (1, K)) if not joint else np.arange(N)
    for t in range(T + 1):
        if t > 0:
            u = U[t - 1] if use_u else np.full(K, NOCMD)
            X = move(g, X.ravel(), np.tile(u, N), eps_a, rng).reshape(N, K)
        if keep: Ph[t] = nxt
        ll = sensor.loglik(g, Z[t])
        if t == 0:    # uniform PRIOR, data-driven PROPOSAL (importance sampling)
            mix = np.exp(ll - ll.max()).sum(0); mix = 0.95 * mix / mix.sum() + 0.05 / S
            X = rng.choice(S, (N, K), p=mix); prop = mix[X]
        LL = ll.T[X]; Lm = np.exp(LL - LL.max())
        if joint:
            pr = Lm[:, AR[None, :], perms].prod(2)
            assoc[t] = perms[(w[:, None] * pr).sum(0).argmax()]
            f = pr.sum(1); f = f / prop.prod(1) if t == 0 else f
            w = w * f; s = w.sum(); ok = np.isfinite(s) and s > 1e-300
            if ok: w = w / s
            else:
                mix = np.exp(ll - ll.max()).sum(0); mix /= mix.sum()
                X = rng.choice(S, (N, K), p=mix); w = np.full(N, 1.0 / N)
            wj = [w] * K
        else:
            Lj = (w[:, :, None] * Lm).sum(0)
            if soft:
                q = sinkhorn(Lj); assoc[t] = hungarian(-np.log(q + 1e-300)); a = assoc[t]
                f = (Lm * q[None, :, :]).sum(2)
            else:
                a = hungarian(-np.log(Lj + 1e-300)); assoc[t] = a; f = Lm[:, AR, a]
            w = w * (f / prop if t == 0 else f)
            s = w.sum(0)
            for j in np.flatnonzero(~(np.isfinite(s) & (s > 1e-300))):
                mix = np.exp(ll[a[j]] - ll[a[j]].max()); mix /= mix.sum()
                X[:, j] = rng.choice(S, N, p=mix); w[:, j] = 1.0; s[j] = N
            w = w / s; wj = [w[:, j] for j in range(K)]
        for j in range(K):
            h = np.bincount(X[:, j], weights=wj[j], minlength=S); est[j, t] = h.argmax()
            if keep:
                H[t, j] = h; Xh[t] = X
                best[t, j] = int(np.argmax(np.where(X[:, j] == est[j, t], wj[j], -1.0)))
        if t == T: break
        if joint:
            if 1.0 / np.sum(w ** 2) < N / 2: nxt = systematic(w, rng); X = X[nxt]; w = np.full(N, 1.0 / N)
            else: nxt = np.arange(N)
        else:
            nxt = np.tile(np.arange(N)[:, None], (1, K))
            for j in range(K):
                if 1.0 / np.sum(w[:, j] ** 2) < N / 2:
                    idx = systematic(w[:, j], rng); nxt[:, j] = idx; X[:, j] = X[idx, j]; w[:, j] = 1.0 / N
    est_f = est.copy()
    if lag > 0:                                                         # fixed-lag smoothing through the particle ancestry
        for j in range(K):
            for t in range(T + 1):
                tt = min(t + lag, T); p = int(best[tt, j])
                for s_ in range(tt, t, -1):
                    p = int(Ph[s_][p] if joint else Ph[s_][p, j])
                est[j, t] = Xh[t][p, j]
    res = dict(est=est, est_filt=est_f, assoc=assoc, kind="pf", H=H if keep else None, path=None)
    if keep:
        cache = {}

        def path(t, j):
            if (t, j) in cache: return cache[(t, j)]
            p = int(best[t, j]); out = [int(Xh[t][p, j])]
            for s_ in range(t, 0, -1):
                p = int(Ph[s_][p] if joint else Ph[s_][p, j]); out.append(int(Xh[s_ - 1][p, j]))
            cache[(t, j)] = out[::-1]; return cache[(t, j)]
        res["path"] = path
    return res


# ============================================================ Kalman filter
def nearest_cells(g, pos):
    d2 = (g.ROW[None, :] - pos[:, 0:1]) ** 2 + (g.COL[None, :] - pos[:, 1:2]) ** 2
    return d2.argmin(1)


def step_moments(g, cell, u, eps):
    """Mean and covariance of the one-step displacement (drow, dcol) of an agent in `cell` that is commanded `u`."""
    nb = g.NB[cell]; valid = nb >= 0; n = int(valid.sum())
    if u == STAY or n == 0: return np.zeros(2), np.zeros((2, 2))
    p = np.zeros(4)
    if n == 1: p[valid] = 1.0
    else:
        p[valid] = eps / (n - 1)
        if valid[u]: p[u] = 1 - eps
        else: p[valid] = 1.0 / n
    d = np.array([(DIRS[k][0], DIRS[k][1]) for k in range(4)], float)       # (drow, dcol) per direction
    m = p @ d; C = (d - m).T @ ((d - m) * p[:, None])
    return m, C


def run_kf_u(g, sensor, world, eps_a, q0=0.03, lag=0):
    """Command-aware Kalman filter: state [r c]; the prediction adds the expected step of a COMMAND u_c (control input) with the
    exact step covariance.  Which command belongs to which track is unknown, so it is part of the data association: Hungarian
    on track x command (best-matching reading), then Hungarian on track x reading with the chosen predictions."""
    K, T = world["K"], world["T"]; Z = world["Z"]; U = world["U"]; sg2 = sensor.level ** 2
    x = Z[0].astype(float).copy(); P = np.tile(sg2 * np.eye(2), (K, 1, 1)); Rm = sg2 * np.eye(2)
    pos = np.zeros((T + 1, K, 2)); cov = np.zeros((T + 1, K, 2, 2)); est = np.zeros((K, T + 1), int); assoc = np.zeros((T + 1, K), int); cmd = np.zeros((T + 1, K), int)
    xf = np.zeros((T + 1, K, 2)); Pf = np.zeros((T + 1, K, 2, 2)); xp = np.zeros((T + 1, K, 2)); Pp = np.zeros((T + 1, K, 2, 2)); mv = np.zeros((T + 1, K, 2))
    xf[0] = xp[0] = x; Pf[0] = Pp[0] = P; pos[0] = x; cov[0] = P; est[:, 0] = nearest_cells(g, x); assoc[0] = np.arange(K); cmd[0] = np.arange(K)
    for t in range(1, T + 1):
        cell = nearest_cells(g, x); mu = np.zeros((K, K, 2)); Qc = np.zeros((K, K, 2, 2))
        for i in range(K):
            for c in range(K):
                mu[i, c], Qc[i, c] = step_moments(g, int(cell[i]), int(U[t - 1][c]), eps_a)
        cost = np.zeros((K, K))
        for i in range(K):
            for c in range(K):
                S = P[i] + Qc[i, c] + q0 * np.eye(2) + Rm; Si = np.linalg.inv(S); d = Z[t] - (x[i] + mu[i, c])[None, :]
                cost[i, c] = (np.einsum("ma,ab,mb->m", d, Si, d) + np.log(np.linalg.det(S))).min()
        ac = hungarian(cost); cmd[t] = ac                                     # ac[i] = command (agent index) used by track i
        xn = np.array([x[i] + mu[i, ac[i]] for i in range(K)]); Pn = np.array([P[i] + Qc[i, ac[i]] + q0 * np.eye(2) for i in range(K)])
        xp[t] = xn; Pp[t] = Pn; mv[t] = np.array([mu[i, ac[i]] for i in range(K)])
        S = Pn + Rm; Si = np.linalg.inv(S); d = Z[t][None, :, :] - xn[:, None, :]
        c2 = np.einsum("ima,iab,imb->im", d, Si, d) + np.log(np.linalg.det(S))[:, None]
        a = hungarian(c2); assoc[t] = a
        y = Z[t][a] - xn; Kg = Pn @ Si
        x = xn + np.einsum("iab,ib->ia", Kg, y); P = Pn - Kg @ Pn; P = 0.5 * (P + P.transpose(0, 2, 1))
        xf[t] = x; Pf[t] = P; pos[t] = x; cov[t] = P; est[:, t] = nearest_cells(g, x)
    est_f = est.copy()
    if lag > 0:
        sm = np.zeros((T + 1, K, 2))
        for t in range(T + 1):
            tt = min(t + lag, T); xs = xf[tt].copy()
            for s_ in range(tt - 1, t - 1, -1):                                # RTS with F = I, control input already in xp
                C = np.einsum("iab,ibc->iac", Pf[s_], np.linalg.inv(Pp[s_ + 1]))
                xs = xf[s_] + np.einsum("iab,ib->ia", C, xs - xp[s_ + 1])
            sm[t] = xs; est[:, t] = nearest_cells(g, xs)
        pos = sm
    return dict(est=est, est_filt=est_f, assoc=assoc, kind="kf", pos=pos, cov=cov, cmd=cmd)


def run_kf(g, sensor, world, qacc=0.25, v0=1.0, lag=0):
    """One constant-velocity Kalman filter [r c vr vc] per agent, position measurements, GNN association (Hungarian on
    Mahalanobis distance + log det S).  lag > 0: fixed-lag Rauch-Tung-Striebel smoothing of the estimates."""
    K, T = world["K"], world["T"]; Z = world["Z"]; sg2 = sensor.level ** 2
    F = np.eye(4); F[0, 2] = F[1, 3] = 1.0
    Q = qacc * np.array([[.25, 0, .5, 0], [0, .25, 0, .5], [.5, 0, 1, 0], [0, .5, 0, 1]]); Rm = sg2 * np.eye(2)
    x = np.zeros((K, 4)); x[:, :2] = Z[0]; P = np.tile(np.diag([sg2, sg2, v0 ** 2, v0 ** 2]), (K, 1, 1))
    pos = np.zeros((T + 1, K, 2)); cov = np.zeros((T + 1, K, 2, 2)); est = np.zeros((K, T + 1), int); assoc = np.zeros((T + 1, K), int)
    xf = np.zeros((T + 1, K, 4)); Pf = np.zeros((T + 1, K, 4, 4)); xp = np.zeros((T + 1, K, 4)); Pp = np.zeros((T + 1, K, 4, 4))
    xf[0] = xp[0] = x; Pf[0] = Pp[0] = P
    pos[0] = x[:, :2]; cov[0] = P[:, :2, :2]; est[:, 0] = nearest_cells(g, x[:, :2]); assoc[0] = np.arange(K)
    for t in range(1, T + 1):
        x = x @ F.T; P = F @ P @ F.T + Q; xp[t] = x; Pp[t] = P
        S = P[:, :2, :2] + Rm; Si = np.linalg.inv(S); d = Z[t][None, :, :] - x[:, None, :2]
        cost = np.einsum("ima,iab,imb->im", d, Si, d) + np.log(np.linalg.det(S))[:, None]
        a = hungarian(cost); assoc[t] = a
        y = Z[t][a] - x[:, :2]; Kg = P[:, :, :2] @ Si
        x = x + np.einsum("iab,ib->ia", Kg, y); P = P - Kg @ P[:, :2, :]; P = 0.5 * (P + P.transpose(0, 2, 1))
        xf[t] = x; Pf[t] = P
        pos[t] = x[:, :2]; cov[t] = P[:, :2, :2]; est[:, t] = nearest_cells(g, x[:, :2])
    est_f = est.copy()
    if lag > 0:
        Pinv = np.linalg.inv(Pp[1:]) if T > 0 else None; sm = np.zeros((T + 1, K, 2))
        for t in range(T + 1):
            tt = min(t + lag, T); xs = xf[tt].copy()
            for s_ in range(tt - 1, t - 1, -1):
                C = Pf[s_] @ F.T @ Pinv[s_]                              # Pinv[s_] = inverse of Pp[s_ + 1]
                xs = xf[s_] + np.einsum("iab,ib->ia", C, xs - xp[s_ + 1])
            sm[t] = xs[:, :2]; est[:, t] = nearest_cells(g, xs[:, :2])
        pos = sm
    return dict(est=est, est_filt=est_f, assoc=assoc, kind="kf", pos=pos, cov=cov)


# ============================================================ evaluation
def evaluate(g, world, res):
    """Path accuracy per agent (best one-to-one matching of tracks to agents), association accuracy, Manhattan error vs t."""
    K, T = world["K"], world["T"]; X, arr, est = world["X"], world["arr"], res["est"]
    M = np.zeros((K, K))
    for j in range(K):
        L = arr[j] + 1; M[:, j] = (est[:, :L] == X[j, :L][None, :]).sum(1)
    rows = hungarian(-M); trk = np.zeros(K, int)
    for i, j in enumerate(rows): trk[j] = i
    acc = np.array([M[trk[j], j] / (arr[j] + 1) * 100 for j in range(K)])
    em = est[trk]
    ok = np.stack([(res["assoc"][:, trk[j]] == world["slot"][:, j]) for j in range(K)], 1)     # (T+1, K)
    assoc_ok = float(ok.mean() * 100); assoc_t = ok.mean(1) * 100
    cov = [np.mean([X[j, t] in est[:, t] for t in range(arr[j] + 1)]) for j in range(K)]
    err = np.abs(g.ROW[em] - g.ROW[X]) + np.abs(g.COL[em] - g.COL[X])
    for j in range(K): err[j, arr[j] + 1:] = -1
    return dict(acc_agents=acc, acc=float(acc.mean()), assoc=assoc_ok, assoc_t=assoc_t, trk=trk, est_m=em, err=err, pos_acc=float(np.mean(cov) * 100))


# ============================================================ one trial / batches / sweeps
DEFAULT_CFG = dict(case=RANDOM_CASE, R=8, C=32, K=3, kind="pos", level=0.4, eps=0.2, eps_a=0.2, N=1000, use_u=True,
                   pf_mode="factored", force=True, encounter=True, kf_q=0.15, lag=8, map_seed=None)


def tmax_for(g):
    span = g.R + g.C; return int(3.0 * max(6, int(0.85 * span))) + 20


def build_world(cfg, rng):
    """Grid + scenario for a configuration.  cfg['map_seed'] fixes the obstacle map (same map every time)."""
    if cfg["case"] in LAB_CASES:
        g = Grid(LAB_MAZE); st, gl = LAB_CASES[cfg["case"]]
        scn = dict(starts=[g.idx[r, c] for r, c in st], goals=[g.idx[r, c] for r, c in gl])
        scn = dict(starts=[int(v) for v in scn["starts"]], goals=[int(v) for v in scn["goals"]])
        dist = [dist_field(g, v) for v in scn["goals"]]
        scn["planned"] = [plan_path(g, d, s_) for d, s_ in zip(dist, scn["starts"])]
        scn.update(all_intersect=True, encounter=True)
    else:
        mrng = np.random.default_rng(cfg["map_seed"]) if cfg.get("map_seed") is not None else rng
        g = random_grid(int(cfg["R"]), int(cfg["C"]), mrng); scn = make_scenario(g, int(cfg["K"]), rng, cfg["force"], encounter=cfg["encounter"])
    return g, scn


def run_trial(cfg, rng, g=None, scn=None, which=("pf", "kf"), keep=False):
    if g is None: g, scn = build_world(cfg, rng)
    sensor = Sensor(cfg["kind"], cfg["level"]); lag = int(cfg.get("lag", 0))
    world = simulate(g, scn["starts"], scn["goals"], cfg["eps"], sensor, tmax_for(g), rng)
    out = dict(g=g, scn=scn, world=world, sensor=sensor)
    for name in which:
        t0 = time.perf_counter()
        if name == "pf": res = run_pf(g, sensor, world, int(cfg["N"]), cfg["eps_a"], cfg["use_u"], cfg["pf_mode"], rng, keep, lag=lag)
        elif name == "kf" and sensor.kind == "pos":
            res = run_kf_u(g, sensor, world, cfg["eps_a"], lag=lag) if cfg.get("use_u", True) else run_kf(g, sensor, world, cfg["kf_q"], lag=lag)
        else: continue
        out[name] = dict(res=res, ev=evaluate(g, world, res), time=time.perf_counter() - t0)
    return out


def batch(cfg, n, rng, which=("pf", "kf"), progress=None, stop=lambda: False):
    pos = {k: [] for k in which}; acc = {k: [] for k in which}; asc = {k: [] for k in which}; mn = {k: [] for k in which}; errs = {k: [] for k in which}; tm = {k: [] for k in which}
    for i in range(n):
        if stop(): break
        o = run_trial(cfg, rng, which=which)
        for k in which:
            if k not in o: continue
            ev = o[k]["ev"]; acc[k].append(ev["acc"]); pos[k].append(ev["pos_acc"]); asc[k].append(ev["assoc"]); mn[k].append(ev["acc_agents"].min()); tm[k].append(o[k]["time"])
            e = ev["err"].astype(float); e[e < 0] = np.nan; errs[k].append(e)
        if progress: progress(i + 1, n)
    out = {}
    for k in which:
        if not acc[k]: continue
        W = max(e.shape[1] for e in errs[k]); pad = np.full((len(errs[k]), W), np.nan)
        for i, e in enumerate(errs[k]):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore"); pad[i, :e.shape[1]] = np.nanmean(e, 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); curve = np.nanmean(pad, 0)
        out[k] = dict(acc=float(np.mean(acc[k])), pos=float(np.mean(pos[k])), acc_std=float(np.std(acc[k])), assoc=float(np.mean(asc[k])), worst=float(np.mean(mn[k])),
                      time=float(np.mean(tm[k])), curve=curve, n=len(acc[k]))
    return out


SWEEPS = {
    "grid": ("Grid size (rows x columns)", [(4, 16), (8, 32), (12, 48), (16, 64), (24, 96), (32, 128), (48, 192)]),
    "agents": ("Number of agents K", [2, 3, 4, 5, 6, 8, 10, 12]),
    "sensor": ("Sensor noise", None),
    "move": ("Movement error eps_m", [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6]),
    "particles": ("Number of particles N", [10, 25, 50, 100, 200, 500, 1000, 2000, 5000]),
}


def sensor_values(kind):
    return [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.2, 1.6] if kind == "pos" else [0.01, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]


def apply_sweep(cfg, name, v):
    c = dict(cfg); c["case"] = RANDOM_CASE; c["map_seed"] = None
    if name == "grid": c["R"], c["C"] = v
    elif name == "agents": c["K"] = v
    elif name == "sensor": c["level"] = v
    elif name == "move": c["eps"] = v; c["eps_a"] = v
    elif name == "particles": c["N"] = v
    return c


def sweep(cfg, name, runs, rng, which=("pf", "kf"), progress=None, stop=lambda: False):
    vals = sensor_values(cfg["kind"]) if name == "sensor" else SWEEPS[name][1]; out = []
    for i, v in enumerate(vals):
        if stop(): break
        c = apply_sweep(cfg, name, v)
        b = batch(c, runs, rng, which, stop=stop)
        out.append((v, b))
        if progress: progress(i + 1, len(vals), f"{name} = {v}")
    return out


def limit_of(points, key, thr=90.0, smallest=False):
    ok = [(v, b[key]["acc"]) for v, b in points if key in b]
    if not ok: return None
    if smallest:
        for v, a in ok:
            if a >= thr: return v
        return None
    last = None
    for v, a in ok:
        if a >= thr: last = v
        else: break
    return last


# ============================================================ drawing (module level)
def draw_base(ax, g):
    ax.clear()
    ax.imshow(np.where(g.maze == 1, 0.33, 1.0), cmap="gray", vmin=0, vmax=1, extent=(0, g.C, g.R, 0), interpolation="nearest", zorder=0)
    ax.set_xlim(0, g.C); ax.set_ylim(g.R, 0); ax.set_aspect("equal"); ax.axis("off")
    if g.R * g.C <= 900:
        for r in range(g.R + 1): ax.plot([0, g.C], [r, r], color="#aaaaaa", lw=.4, zorder=1)
        for c in range(g.C + 1): ax.plot([c, c], [0, g.R], color="#aaaaaa", lw=.4, zorder=1)
    if g.R * g.C <= 130:
        for i in range(g.S): ax.text(g.COL[i] + .05, g.ROW[i] + .05, str(i + 1), fontsize=5, color="#999999", va="top", zorder=1)


def cxy(g, cells, dy=0.0):
    cells = np.asarray(cells, int); return g.COL[cells] + .5, g.ROW[cells] + .5 + dy


def offsets(cells):
    cells = list(cells); dx = np.zeros(len(cells))
    for c in set(cells):
        m = [i for i, x in enumerate(cells) if x == c]
        for k, i in enumerate(m): dx[i] = (k - (len(m) - 1) / 2) * 0.25
    return dx


def draw_agent(ax, g, cell, j, dx=0.0, ring=False):
    x, y = g.COL[cell] + .5 + dx, g.ROW[cell] + .5; col = COLORS[j % 20]; big = g.C <= 40
    ax.plot([x], [y], "o", ms=11 if big else 7, mfc="none" if ring else col, mec=col, mew=2, zorder=6)
    if big: ax.text(x, y, letter(j), color=col if ring else "white", ha="center", va="center", fontsize=7, fontweight="bold", zorder=7)


def draw_truth(ax, g, scn, w, t):
    draw_base(ax, g); K = w["K"]
    for j in range(K):
        col = COLORS[j % 20]; dy = (j - (K - 1) / 2) * 0.05
        x, y = cxy(g, w["starts"][j]); ax.add_patch(Rectangle((x[()] - .25, y[()] - .25), .5, .5, fc=col, ec="none", alpha=.4, zorder=2))
        x, y = cxy(g, w["goals"][j]); ax.plot([x], [y], "*", color=col, ms=14 if g.C <= 40 else 9, alpha=.85, zorder=3)
        if scn.get("planned"): ax.plot(*cxy(g, scn["planned"][j], dy), ":", color=col, lw=1, alpha=.6, zorder=3)
        ax.plot(*cxy(g, w["X"][j, :t + 1], dy), "-", color=col, lw=1.8, zorder=4)
    dx = offsets(w["X"][:, t])
    for j in range(K): draw_agent(ax, g, w["X"][j, t], j, dx[j])
    ax.set_title(f"GROUND TRUTH (t = {t} of {w['T']}, obstacles {g.obst * 100:.0f} %, fixed): solid = travelled, dotted = planned, square = start, star = goal", fontsize=8)


def draw_estimate(ax, g, w, o, name, t):
    d = o[name]; res, ev = d["res"], d["ev"]; K = w["K"]; trk = ev["trk"]; arr = w["arr"]
    draw_base(ax, g); owner = np.zeros(K, int); owner[trk] = np.arange(K)
    if name == "pf" and res["H"] is not None:
        Hn = res["H"][t] / np.maximum(res["H"][t].max(1, keepdims=True), 1e-12); best = Hn.argmax(0); val = Hn.max(0)
        col = np.array([COLORS[owner[i] % 20][:3] for i in range(K)]); rgba = np.zeros((g.R, g.C, 4))
        rgba[g.ROW, g.COL, :3] = col[best]; rgba[g.ROW, g.COL, 3] = 0.6 * val * (val > 0.03)
        ax.imshow(rgba, extent=(0, g.C, g.R, 0), interpolation="nearest", zorder=2)
        ax.set_xlim(0, g.C); ax.set_ylim(g.R, 0)
    ring = []
    for i in range(K):
        j = owner[i]; tt = min(t, arr[j]); col = COLORS[j % 20]; dy = (j - (K - 1) / 2) * 0.05
        if name == "pf":
            path = res["path"](tt, i) if res["path"] else None
            if path is not None: ax.plot(*cxy(g, path, dy), "--", color=col, lw=1.6, zorder=4)
            else: ax.plot(*cxy(g, res["est"][i, :tt + 1], dy), "--", color=col, lw=1.2, zorder=4)
            ring.append(int(res["est"][i, tt]))
        else:
            P = res["pos"][:tt + 1, i]; ax.plot(P[:, 1] + .5, P[:, 0] + .5 + dy, "--", color=col, lw=1.6, zorder=4)
            ev_, evec = np.linalg.eigh(res["cov"][tt, i]); ang = np.degrees(np.arctan2(evec[1, 1], evec[0, 1]))
            ax.add_patch(Ellipse((P[-1, 1] + .5, P[-1, 0] + .5), 4 * np.sqrt(max(ev_[1], 1e-6)), 4 * np.sqrt(max(ev_[0], 1e-6)), angle=ang,
                                 fc="none", ec=col, lw=1, zorder=5))
            ring.append(int(res["est"][i, tt]))
    dx = offsets(ring)
    for i in range(K): draw_agent(ax, g, ring[i], owner[i], dx[i], ring=True)
    for j in range(K):
        x, y = cxy(g, w["X"][j, t]); ax.plot([x], [y], "x", color="k", ms=6 if g.C <= 40 else 4, mew=1.4, zorder=8)
    if o["sensor"].kind == "pos":                       # DATA-ASSOCIATION EVIDENCE: reading slot e_m -> track it was assigned to
        Zt = w["Z"][t]
        for m in range(K):
            ax.plot([Zt[m, 1] + .5], [Zt[m, 0] + .5], "+", color="#444444", ms=6, mew=1, zorder=8)
            if g.C <= 40: ax.text(Zt[m, 1] + .62, Zt[m, 0] + .42, f"e{m + 1}", fontsize=6, color="#444444", zorder=8)
        for i in range(K):
            m = int(res["assoc"][t][i]); j = owner[i]; tt = min(t, arr[j])
            cx, cy = (g.COL[ring[i]] + .5 + dx[i]), g.ROW[ring[i]] + .5
            ax.plot([Zt[m, 1] + .5, cx], [Zt[m, 0] + .5, cy], "-", color=COLORS[j % 20], lw=.8, alpha=.8, zorder=7)
    ax.set_title(f"ESTIMATE - {'PARTICLE FILTER' if name == 'pf' else 'KALMAN FILTER'}: dashed = estimated path, ring = estimated position, "
                 f"black x = true position, + e_m = reading slots joined to the track they were assigned to" + (", shade = belief" if name == "pf" else ", ellipse = 2-sigma"), fontsize=7)


def assoc_str(slots):
    K = len(slots); arr = [0] * K
    for j, m in enumerate(slots): arr[m] = j
    s = " ".join(f"e{m + 1}:{letter(a)}" for m, a in enumerate(arr))
    return (("wx " if arr == [0, 1] else "wy ") + s) if K == 2 else s


# ============================================================ GUI
class App:
    def __init__(s, root):
        s.root = root; s.rng = np.random.default_rng(); s.g = None; s.scn = None; s.o = None; s.t = 0; s.job = None; s.lock = False
        s.batch_res = None; s.sweeps = {}; s.running = False; s.stop_flag = threading.Event(); s.q = queue.Queue(); s.map_seed = int(s.rng.integers(1 << 30))
        root.title("Lab 5 (part 2) - Tracking multiple agents with a particle filter and a Kalman filter"); root.geometry("1500x930")
        s.build_top()
        s.nb = ttk.Notebook(root); s.nb.pack(fill="both", expand=True, padx=4, pady=2)
        pages = [ttk.Frame(s.nb) for _ in range(5)]
        for p, txt in zip(pages, ["  Tracking (animation)  ", "  Truth vs estimate (table)  ", "  Accuracy and data association  ", "  Limits: accuracy >= 90 %  ", "  Model and notes  "]): s.nb.add(p, text=txt)
        s.build_t1(pages[0]); s.build_t2(pages[1]); s.build_t3(pages[2]); s.build_t4(pages[3]); s.build_t5(pages[4])
        s.on_case(); s.on_sensor(init=True); s.new_scenario()

    def build_top(s):
        top = ttk.LabelFrame(s.root, text="Scenario and parameters"); top.pack(fill="x", padx=6, pady=2)
        r0 = ttk.Frame(top); r0.pack(fill="x")
        s.v_case = tk.StringVar(value=RANDOM_CASE); s.v_sensor = tk.StringVar(value="Position (sigma in cells)")
        s.v_mode = tk.StringVar(value="factored (soft association)"); s.v_u = tk.BooleanVar(value=True)
        s.v_force = tk.BooleanVar(value=True); s.v_enc = tk.BooleanVar(value=True)
        ttk.Label(r0, text=" Case:").pack(side="left")
        cb = ttk.Combobox(r0, textvariable=s.v_case, state="readonly", width=38, values=[RANDOM_CASE] + list(LAB_CASES)); cb.pack(side="left", padx=3)
        cb.bind("<<ComboboxSelected>>", lambda e: (s.on_case(), s.new_scenario()))
        ttk.Label(r0, text="Sensor:").pack(side="left", padx=(8, 2))
        cs = ttk.Combobox(r0, textvariable=s.v_sensor, state="readonly", width=22, values=["Position (sigma in cells)", "4-bit wall bits (Es)"]); cs.pack(side="left")
        cs.bind("<<ComboboxSelected>>", lambda e: s.on_sensor())
        ttk.Label(r0, text="PF:").pack(side="left", padx=(8, 2))
        ttk.Combobox(r0, textvariable=s.v_mode, state="readonly", width=26, values=["factored (soft association)", "joint (all K! associations)"]).pack(side="left")
        for var, txt in ((s.v_u, "Tracker knows commands u (PF)"), (s.v_force, "Paths intersect"), (s.v_enc, "+ close encounter")):
            ttk.Checkbutton(r0, text=txt, variable=var).pack(side="left", padx=5)
        r1 = ttk.Frame(top); r1.pack(fill="x")
        s.v_R = tk.IntVar(value=8); s.v_C = tk.IntVar(value=32); s.v_K = tk.IntVar(value=3); s.v_em = tk.DoubleVar(value=0.2); s.v_ea = tk.DoubleVar(value=0.2)
        s.v_lvl = tk.DoubleVar(value=0.4); s.v_N = tk.IntVar(value=1000); s.v_lag = tk.IntVar(value=8); s.v_dl = tk.IntVar(value=250); s.v_nb = tk.IntVar(value=20)
        pct = lambda v: f"{v * 100:.0f} %"; num = lambda v: f"{int(v)}"
        s.sliders = {}
        for key, txt, var, lo, hi, res, fmt in (("R", "Grid rows", s.v_R, 4, 64, 1, num), ("C", "Grid columns", s.v_C, 8, 256, 1, num),
                                                ("K", "Agents K", s.v_K, 2, 12, 1, num), ("em", "Movement error eps (true)", s.v_em, 0.05, 0.6, 0.01, pct),
                                                ("ea", "Tracker's assumed eps", s.v_ea, 0.05, 0.6, 0.01, pct), ("lvl", "Sensor noise", s.v_lvl, 0.1, 2.0, 0.05, lambda v: f"{v:.2f}"),
                                                ("N", "Particles N", s.v_N, 10, 5000, 10, num), ("lag", "Smoothing lag", s.v_lag, 0, 15, 1, num),
                                                ("dl", "Animation delay (ms)", s.v_dl, 50, 1000, 10, num), ("nb", "Batch runs", s.v_nb, 5, 100, 5, num)):
            f = ttk.Frame(r1); f.pack(side="left", padx=3)
            lab = tk.StringVar(); s.sliders[key] = (lab, txt, fmt)
            ttk.Label(f, textvariable=lab, font=("TkDefaultFont", 8)).pack(anchor="w")
            var.trace_add("write", lambda *a, v=var, k=key: s.set_label(k, v))
            sc = tk.Scale(f, from_=lo, to=hi, resolution=res, orient="horizontal", variable=var, length=100, sliderlength=12, width=9, font=("TkDefaultFont", 8), showvalue=False)
            sc.pack(); s.sliders[key] += (sc,); s.set_label(key, var)
        bf = ttk.Frame(r1); bf.pack(side="left", padx=8)
        s.b_new = ttk.Button(bf, text="New scenario", command=s.new_scenario); s.b_new.pack(side="left", padx=2)
        s.b_run = ttk.Button(bf, text="Run (new noise)", command=s.run); s.b_run.pack(side="left", padx=2)
        s.b_batch = ttk.Button(bf, text="Batch", command=s.run_batch); s.b_batch.pack(side="left", padx=2)

    def set_label(s, key, var):
        lab, txt, fmt = s.sliders[key][:3]
        if key == "lvl": txt = "Sensor noise sigma (cells)" if s.v_sensor.get().startswith("Pos") else "Sensor noise Es"
        lab.set(f"{txt} = {fmt(var.get())}")

    def on_case(s):
        lab = s.v_case.get() in LAB_CASES
        if lab: s.v_K.set(2)
        for key in ("R", "C", "K"): s.sliders[key][3].config(state="disabled" if lab else "normal")

    def on_sensor(s, init=False):
        pos = s.v_sensor.get().startswith("Pos"); sc = s.sliders["lvl"][3]
        if pos: sc.config(from_=0.1, to=2.0, resolution=0.05); s.v_lvl.set(0.4)
        else: sc.config(from_=0.01, to=0.5, resolution=0.01); s.v_lvl.set(0.1)
        s.set_label("lvl", s.v_lvl)

    def cfg(s):
        return dict(case=s.v_case.get(), R=s.v_R.get(), C=s.v_C.get(), K=s.v_K.get(), kind="pos" if s.v_sensor.get().startswith("Pos") else "bits",
                    level=float(s.v_lvl.get()), eps=float(s.v_em.get()), eps_a=float(s.v_ea.get()), N=int(s.v_N.get()), use_u=s.v_u.get(),
                    pf_mode="joint" if s.v_mode.get().startswith("joint") else "factored", force=s.v_force.get(), encounter=s.v_enc.get(), kf_q=DEFAULT_CFG["kf_q"],
                    lag=int(s.v_lag.get()), map_seed=s.map_seed)

    def build_t1(s, p):
        L = ttk.Frame(p); L.pack(side="left", fill="both", padx=4, pady=4); R = ttk.Frame(p); R.pack(side="left", fill="both", expand=True, padx=4, pady=4)
        s.fig = Figure(figsize=(8.6, 5.4), dpi=80); s.ax1 = s.fig.add_axes([0.005, 0.54, 0.99, 0.41]); s.ax2 = s.fig.add_axes([0.005, 0.03, 0.99, 0.41])
        s.cv = FigureCanvasTkAgg(s.fig, L); s.cv.get_tk_widget().pack(fill="x")
        bar = ttk.Frame(L); bar.pack(fill="x", pady=2); ttk.Label(bar, text=" t").pack(side="left")
        s.tsc = tk.Scale(bar, from_=0, to=30, orient="horizontal", length=300, sliderlength=13, width=9, command=s.on_t); s.tsc.pack(side="left", padx=4)
        ttk.Button(bar, text="<", width=3, command=lambda: s.step(-1)).pack(side="left"); ttk.Button(bar, text=">", width=3, command=lambda: s.step(1)).pack(side="left")
        s.bplay = ttk.Button(bar, text="Play", width=7, command=s.play); s.bplay.pack(side="left", padx=4)
        s.v_trk = tk.IntVar(value=0)
        for k, txt in enumerate(["Particle filter", "Kalman filter"]): ttk.Radiobutton(bar, text=txt, variable=s.v_trk, value=k, command=s.on_trk).pack(side="left", padx=4)
        s.info = tk.Label(L, text="Press 'New scenario' / 'Run'.", justify="left", anchor="w", wraplength=800, bg="#eeeeee", padx=6, pady=4, font=("TkDefaultFont", 9))
        s.info.pack(fill="x", pady=3)
        ttk.Label(R, text="Data-association log (which slot e_m came from which agent), every time step").pack(anchor="w")
        cols = ("t", "true association", "PF estimate", "PF ok", "KF estimate", "KF ok"); fr = ttk.Frame(R); fr.pack(fill="both", expand=True)
        s.log = ttk.Treeview(fr, columns=cols, show="headings", height=26)
        for c, wd in zip(cols, (40, 190, 190, 50, 190, 50)): s.log.heading(c, text=c); s.log.column(c, width=wd, anchor="center")
        sb = ttk.Scrollbar(fr, orient="vertical", command=s.log.yview); s.log.configure(yscrollcommand=sb.set)
        s.log.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y")
        s.log.tag_configure("bad", background="#ffd0d0"); s.log.bind("<<TreeviewSelect>>", s.on_row)

    def build_t2(s, p):
        bar = ttk.Frame(p); bar.pack(fill="x", padx=6, pady=4); ttk.Label(bar, text="Agent:").pack(side="left")
        s.cag = ttk.Combobox(bar, state="readonly", width=6, values=[letter(j) for j in range(12)]); s.cag.current(0); s.cag.pack(side="left", padx=4)
        s.cag.bind("<<ComboboxSelected>>", lambda e: s.fill_cmp())
        for k, txt in enumerate(["Particle filter", "Kalman filter"]): ttk.Radiobutton(bar, text=txt, variable=s.v_trk, value=k, command=s.on_trk).pack(side="left", padx=6)
        s.cmp_lbl = tk.Label(p, text="", justify="left", anchor="w", bg="#eeeeee", padx=8, pady=4, wraplength=1380, font=("TkDefaultFont", 9)); s.cmp_lbl.pack(fill="x", padx=6)
        cols = ("t", "true cell", "estimated cell", "match", "Manhattan error"); fr = ttk.Frame(p); fr.pack(fill="both", expand=True, padx=6, pady=4)
        s.tcmp = ttk.Treeview(fr, columns=cols, show="headings", height=24)
        for c, wd in zip(cols, (60, 170, 170, 80, 120)): s.tcmp.heading(c, text=c); s.tcmp.column(c, width=wd, anchor="center")
        sb = ttk.Scrollbar(fr, orient="vertical", command=s.tcmp.yview); s.tcmp.configure(yscrollcommand=sb.set)
        s.tcmp.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y"); s.tcmp.tag_configure("bad", background="#ffd0d0")

    def build_t3(s, p):
        top = ttk.Frame(p); top.pack(fill="x", padx=6, pady=6)
        cols = ("Tracker", "Path accuracy (mean of agents)", "Worst agent", "Position accuracy (identity-free)", "Association accuracy", ">= 90 % ?", "time per run (s)")
        s.tacc = ttk.Treeview(top, columns=cols, show="headings", height=5)
        for c, wd in zip(cols, (200, 190, 100, 210, 150, 80, 110)): s.tacc.heading(c, text=c); s.tacc.column(c, width=wd, anchor="center")
        s.tacc.pack(side="left")
        s.acc_lbl = tk.Label(top, text="", justify="left", anchor="w", bg="#eeeeee", padx=8, pady=4, wraplength=330, font=("TkDefaultFont", 8)); s.acc_lbl.pack(side="left", padx=8, fill="x", expand=True)
        s.fig3 = Figure(figsize=(14, 5.0), dpi=80); s.cv3 = FigureCanvasTkAgg(s.fig3, p); s.cv3.get_tk_widget().pack(fill="both", expand=True)

    def build_t4(s, p):
        top = ttk.Frame(p); top.pack(fill="x", padx=6, pady=4)
        ttk.Label(top, text="Sweep:").pack(side="left")
        s.v_sw = tk.StringVar(value="agents")
        ttk.Combobox(top, textvariable=s.v_sw, state="readonly", width=30, values=[f"{k}  ({v[0]})" for k, v in SWEEPS.items()]).pack(side="left", padx=4)
        s.v_runs = tk.IntVar(value=8); lab = tk.StringVar(); ttk.Label(top, textvariable=lab, font=("TkDefaultFont", 8)).pack(side="left", padx=(12, 2))
        s.v_runs.trace_add("write", lambda *a: lab.set(f"runs per point = {s.v_runs.get()}")); lab.set("runs per point = 8")
        tk.Scale(top, from_=3, to=40, orient="horizontal", variable=s.v_runs, length=110, sliderlength=12, width=9, showvalue=False).pack(side="left")
        s.b_sw = ttk.Button(top, text="Run this sweep", command=lambda: s.run_sweep(False)); s.b_sw.pack(side="left", padx=6)
        s.b_swall = ttk.Button(top, text="Run all 5 sweeps", command=lambda: s.run_sweep(True)); s.b_swall.pack(side="left", padx=2)
        ttk.Button(top, text="Stop", command=s.stop_flag.set).pack(side="left", padx=6)
        s.sw_lbl = ttk.Label(top, text="Other parameters = the controls above (grid, K, noise, N, ...). Each point is a new random grid (25-30 % obstacles) + intersecting-path scenario.")
        s.sw_lbl.pack(side="left", padx=8)
        s.fig4 = Figure(figsize=(14, 5.2), dpi=80); s.cv4 = FigureCanvasTkAgg(s.fig4, p); s.cv4.get_tk_widget().pack(fill="both", expand=True)
        cols = ("Sweep", "Particle filter", "Kalman filter", "meaning"); s.tlim = ttk.Treeview(p, columns=cols, show="headings", height=6)
        for c, wd in zip(cols, (210, 260, 260, 640)): s.tlim.heading(c, text=c); s.tlim.column(c, width=wd, anchor="center")
        s.tlim.pack(fill="x", padx=6, pady=4); s.draw_sweeps()

    def build_t5(s, p):
        txt = tk.Text(p, wrap="word", font=("TkDefaultFont", 10), padx=10, pady=8); txt.pack(fill="both", expand=True); txt.insert("1.0", NOTES); txt.config(state="disabled")

    def new_scenario(s):
        s.stop(); s.map_seed = int(s.rng.integers(1 << 30)); c = s.cfg()
        try: s.g, s.scn = build_world(c, s.rng)
        except Exception as e: s.info.config(text=f"Could not build the scenario: {e}"); return
        flag = "" if s.scn["all_intersect"] else "  (could not make all paths intersect - try again)"
        s.info.config(text=f"Grid {s.g.R} x {s.g.C}, {s.g.S} free cells, obstacles {s.g.obst * 100:.1f} % (fixed), {len(s.scn['starts'])} agents.  Paths intersect: {s.scn['all_intersect']}; "
                           f"close encounter planned: {s.scn['encounter']}.{flag}"); s.run()

    def run(s):
        s.stop()
        if s.g is None: return
        c = s.cfg(); K = len(s.scn["starts"]); c["K"] = K
        keep = (tmax_for(s.g) + 1) * c["N"] * K <= 6e7
        s.o = run_trial(c, s.rng, g=s.g, scn=s.scn, keep=keep); s.o["cfg"] = c
        if "kf" not in s.o and s.v_trk.get() == 1: s.v_trk.set(0)
        w = s.o["world"]; s.tsc.config(to=w["T"]); s.fill_log(); s.fill_acc(); s.fill_cmp(); s.set_t(0)

    def name(s): return "pf" if (s.v_trk.get() == 0 or "kf" not in s.o) else "kf"

    def fill_log(s):
        o, w = s.o, s.o["world"]; s.log.delete(*s.log.get_children())
        est = {}
        for n in ("pf", "kf"):
            if n in o: est[n] = [assoc_str(o[n]["res"]["assoc"][t][o[n]["ev"]["trk"]]) for t in range(w["T"] + 1)]
        for t in range(w["T"] + 1):
            tr = assoc_str(w["slot"][t]); row = [t, tr]; bad = False
            for n in ("pf", "kf"):
                if n in o:
                    ok = list(o[n]["res"]["assoc"][t][o[n]["ev"]["trk"]]) == list(w["slot"][t]); row += [est[n][t], "yes" if ok else "NO"]; bad |= not ok
                else: row += ["n/a", "-"]
            s.log.insert("", "end", iid=str(t), values=row, tags=("bad",) if bad else ())

    def fill_cmp(s):
        if s.o is None: return
        o, w, g = s.o, s.o["world"], s.o["g"]; n = s.name(); j = min(s.cag.current(), w["K"] - 1); ev = o[n]["ev"]; L = w["arr"][j] + 1
        em = ev["est_m"][j]; match = (em[:L] == w["X"][j, :L]).astype(int)
        s.cmp_lbl.config(text=(f"{'Particle filter' if n == 'pf' else 'Kalman filter'}, agent {letter(j)} reaches its goal at t = {w['arr'][j]} (path = {L} steps).  The run stops when all {w['K']} agents are at their goals (T = {w['T']}).\n"
                               f"match string (1 = estimated cell equals true cell):  {' '.join(map(str, match))}\n"
                               f"sum of matches = {match.sum()} / {L}   ->   PATH ACCURACY of agent {letter(j)} = {match.mean() * 100:.1f} %   (mean of all agents: {ev['acc']:.1f} %)"))
        s.tcmp.delete(*s.tcmp.get_children())
        for t in range(L):
            a, b = int(w["X"][j, t]), int(em[t]); err = abs(g.ROW[a] - g.ROW[b]) + abs(g.COL[a] - g.COL[b])
            s.tcmp.insert("", "end", tags=() if match[t] else ("bad",), values=(t, f"#{a + 1} ({g.ROW[a]},{g.COL[a]})", f"#{b + 1} ({g.ROW[b]},{g.COL[b]})", int(match[t]), int(err)))

    def fill_acc(s):
        s.tacc.delete(*s.tacc.get_children()); o = s.o; thr = lambda a: "yes" if a >= 90 else "no"
        for n, nm in (("pf", "Particle filter"), ("kf", "Kalman filter")):
            if n in o:
                ev = o[n]["ev"]; s.tacc.insert("", "end", values=(f"{nm} (this run)", f"{ev['acc']:.1f} %", f"{ev['acc_agents'].min():.1f} %", f"{ev['pos_acc']:.1f} %", f"{ev['assoc']:.1f} %", thr(ev["acc"]), f"{o[n]['time']:.2f}"))
        if s.batch_res:
            for n, nm in (("pf", "Particle filter"), ("kf", "Kalman filter")):
                if n in s.batch_res:
                    b = s.batch_res[n]; s.tacc.insert("", "end", values=(f"{nm} (mean of {b['n']} runs)", f"{b['acc']:.1f} %", f"{b['worst']:.1f} %", f"{b['pos']:.1f} %", f"{b['assoc']:.1f} %", thr(b["acc"]), f"{b['time']:.2f}"))
        w = o["world"]; c = o["cfg"]
        s.acc_lbl.config(text=(f"PATH ACCURACY = sum of matches / path length per agent, until the agent reaches its goal. "
                               f"POSITION ACCURACY ignores identities; the gap between the two = identity swaps. ASSOCIATION accuracy = share of readings given to the right track (chance = 1/K).\n"
                               f"Grid {o['g'].R}x{o['g'].C} ({o['g'].obst * 100:.0f} % obstacles), K = {w['K']}, sensor {'sigma' if c['kind'] == 'pos' else 'Es'} = {c['level']}, eps = {c['eps']}, N = {c['N']}, lag = {c['lag']}, T = {w['T']}."))
        s.draw_acc()

    def draw_acc(s):
        o = s.o; s.fig3.clear(); a1 = s.fig3.add_subplot(141); a2 = s.fig3.add_subplot(142); a3 = s.fig3.add_subplot(143); a4 = s.fig3.add_subplot(144); K = o["world"]["K"]; x = np.arange(K)
        for k, (n, col, nm) in enumerate((("pf", "#1f77b4", "Particle filter"), ("kf", "#ff7f0e", "Kalman filter"))):
            if n in o: a1.bar(x + (k - .5) * .38, o[n]["ev"]["acc_agents"], .38, color=col, label=nm)
            if n in o:
                e = o[n]["ev"]["err"].astype(float); e[e < 0] = np.nan
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore"); a2.plot(np.nanmean(e, 0), color=col, label=nm)
                at = o[n]["ev"]["assoc_t"]; a4.plot(np.convolve(at, np.ones(5) / 5, mode="same"), color=col, label=f"{nm} ({o[n]['ev']['assoc']:.0f} %)")
            if s.batch_res and n in s.batch_res: a3.plot(s.batch_res[n]["curve"], color=col, label=nm)
        a1.axhline(90, color="k", ls="--", lw=1); a1.set_xticks(x); a1.set_xticklabels([letter(j) for j in range(K)]); a1.set_ylim(0, 105)
        a1.set_ylabel("path accuracy (%)"); a1.set_title("Path accuracy per agent, dashed = 90 %", fontsize=9); a1.legend(fontsize=7, loc="lower right"); a1.grid(alpha=.3, axis="y")
        a2.set_title("Manhattan error vs time (this run)", fontsize=9); a2.set_xlabel("t"); a2.set_ylabel("cells"); a2.grid(alpha=.3); a2.legend(fontsize=7)
        a3.set_title("Mean Manhattan error (batch)" if s.batch_res else "press 'Batch' for the mean over N runs", fontsize=9); a3.set_xlabel("t"); a3.grid(alpha=.3)
        if s.batch_res: a3.legend(fontsize=7)
        a4.axhline(100 / K, color="gray", ls=":", lw=1, label="chance 1/K"); a4.set_ylim(0, 105); a4.set_title("DATA ASSOCIATION: readings given to the right track (%), 5-step mean", fontsize=8)
        a4.set_xlabel("t"); a4.grid(alpha=.3); a4.legend(fontsize=7, loc="lower right")
        s.fig3.tight_layout(); s.cv3.draw_idle()

    def start_job(s, fn, done):
        if s.running: return
        s.running = True; s.stop_flag.clear(); s.q = queue.Queue()
        for b in (s.b_batch, s.b_sw, s.b_swall): b.config(state="disabled")

        def target():
            try: s.q.put(("d", fn(lambda i, n, m="": s.q.put(("p", i, n, m)), s.stop_flag.is_set)))
            except Exception as e: s.q.put(("e", repr(e)))
        threading.Thread(target=target, daemon=True).start(); s.poll(done)

    def poll(s, done):
        fin = None
        try:
            while True:
                m = s.q.get_nowait()
                if m[0] == "p":
                    s.sw_lbl.config(text=f"running ... {m[1]}/{m[2]}  {m[3]}")
                    if m[3] == "": s.acc_lbl.config(text=f"batch: {m[1]}/{m[2]} runs ...")
                else: fin = m; break
        except queue.Empty: pass
        if fin is None: s.root.after(150, lambda: s.poll(done)); return
        s.running = False
        for b in (s.b_batch, s.b_sw, s.b_swall): b.config(state="normal")
        if fin[0] == "e": s.sw_lbl.config(text=f"error: {fin[1]}"); return
        done(fin[1])

    def run_batch(s):
        c = s.cfg(); c["K"] = len(s.scn["starts"]) if s.scn else c["K"]; n = int(s.v_nb.get()); c["map_seed"] = None
        s.start_job(lambda prog, stop: batch(c, n, np.random.default_rng(), progress=prog, stop=stop), s.batch_done)

    def batch_done(s, res):
        s.batch_res = res
        if s.o: s.fill_acc()
        s.nb.select(2)

    def run_sweep(s, all_):
        c = s.cfg(); runs = int(s.v_runs.get()); names = list(SWEEPS) if all_ else [s.v_sw.get().split()[0]]
        which = ("pf", "kf") if c["kind"] == "pos" else ("pf",)

        def job(prog, stop):
            out = {}; rng = np.random.default_rng()
            for k, nm in enumerate(names):
                if stop(): break
                out[nm] = sweep(c, nm, runs, rng, which, progress=lambda i, n, m, k=k, nm=nm: prog(i, n, f"[{nm}] {m}   (sweep {k + 1}/{len(names)})"), stop=stop)
            return out
        s.start_job(job, s.sweep_done)

    def sweep_done(s, res):
        s.sweeps.update(res); s.draw_sweeps(); s.sw_lbl.config(text="done." if not s.stop_flag.is_set() else "stopped (partial results shown).")

    def draw_sweeps(s):
        s.fig4.clear(); s.tlim.delete(*s.tlim.get_children())
        axs = [s.fig4.add_subplot(2, 3, i + 1) for i in range(5)]
        for ax, (nm, (label, _)) in zip(axs, SWEEPS.items()):
            ax.set_title(label, fontsize=9); ax.axhline(90, color="k", ls="--", lw=1); ax.set_ylim(0, 105); ax.grid(alpha=.3); ax.set_ylabel("path accuracy (%)", fontsize=8)
            pts = s.sweeps.get(nm)
            if not pts: ax.text(.5, .5, "not run yet", ha="center", va="center", transform=ax.transAxes, color="#888"); continue
            xs = np.arange(len(pts)); tick = [f"{v[0]}x{v[1]}" if isinstance(v, tuple) else str(v) for v, _ in pts]
            for key, col, lab in (("pf", "#1f77b4", "Particle filter"), ("kf", "#ff7f0e", "Kalman filter")):
                ys = [b[key]["acc"] if key in b else np.nan for _, b in pts]
                if not np.all(np.isnan(ys)): ax.plot(xs, ys, "o-", color=col, label=lab)
            ax.set_xticks(xs); ax.set_xticklabels(tick, fontsize=7, rotation=30); ax.legend(fontsize=7, loc="lower left")
            small = nm == "particles"; lp, lk = limit_of(pts, "pf", smallest=small), limit_of(pts, "kf", smallest=small)
            fm = lambda v: "none reaches 90 %" if v is None else (f"{v[0]}x{v[1]}" if isinstance(v, tuple) else str(v))
            if nm == "particles": mean = "smallest N with accuracy >= 90 %"
            else: mean = "largest tested value (counting from the easy end) with accuracy >= 90 %"
            if "kf" not in pts[0][1]: fk = "n/a (needs position sensor)"
            else: fk = fm(lk)
            s.tlim.insert("", "end", values=(SWEEPS[nm][0], fm(lp), fk, mean))
        ax = s.fig4.add_subplot(2, 3, 6); ax.axis("off")
        ax.text(0, 1, "How to read:\n- dashed line = 90 % goal\n- each point = mean over the runs, a new random grid\n  (25-30 % obstacles) and intersecting-path scenario\n- grid / agents / noise: the LIMIT is the largest value\n  that still reaches 90 %\n- particles: the minimum N that reaches 90 %", va="top", fontsize=8)
        s.fig4.tight_layout(); s.cv4.draw_idle()

    def set_t(s, t):
        s.t = t; s.lock = True; s.tsc.set(t); s.lock = False; s.redraw()
        if s.log.exists(str(t)): s.log.selection_set(str(t)); s.log.see(str(t))

    def on_trk(s):
        s.fill_cmp(); s.redraw()

    def redraw(s):
        if s.o is None: return
        o, w, g, t = s.o, s.o["world"], s.o["g"], s.t; n = s.name()
        draw_truth(s.ax1, g, s.scn, w, t); draw_estimate(s.ax2, g, w, o, n, t); s.cv.draw_idle()
        ev = o[n]["ev"]; em = ev["est_m"]; cur = sum(int(em[j, min(t, w['arr'][j])] == w["X"][j, min(t, w['arr'][j])]) for j in range(w["K"]))
        cmd = "" if t == 0 else "commands u(t-1): " + "  ".join(f"{letter(j)}->{'ENWS'[w['U'][t - 1][j]] if w['U'][t - 1][j] < 4 else 'stay'}" for j in range(w["K"])) + "\n"
        s.info.config(text=(f"t = {t}      {cmd}{'Particle filter' if n == 'pf' else 'Kalman filter'}: {cur} of {w['K']} agents at the correct cell now;  path accuracy of this run = {ev['acc']:.1f} %  "
                            f"(position accuracy {ev['pos_acc']:.1f} %, association {ev['assoc']:.1f} %)\n"
                            f"true association at t: {assoc_str(w['slot'][t])}      estimated: {assoc_str(o[n]['res']['assoc'][t][ev['trk']])}"
                            + ("\nt = 0: the prior is UNIFORM (no start known); particles are drawn from the readings (importance sampling)." if t == 0 else "")))

    def on_t(s, v):
        if s.o and not s.lock: s.set_t(int(float(v)))

    def on_row(s, ev):
        sel = s.log.selection()
        if s.o and sel and int(sel[0]) != s.t: s.set_t(int(sel[0]))

    def step(s, d):
        if s.o: s.set_t(min(s.o["world"]["T"], max(0, s.t + d)))

    def play(s):
        if not s.o: return
        if s.job: return s.stop()
        if s.t >= s.o["world"]["T"]: s.set_t(0)
        s.bplay.config(text="Pause"); s.tick()

    def tick(s):
        if s.t >= s.o["world"]["T"]: return s.stop()
        s.set_t(s.t + 1); s.job = s.root.after(int(s.v_dl.get()), s.tick)

    def stop(s):
        if s.job: s.root.after_cancel(s.job)
        s.job = None; s.bplay.config(text="Play")


NOTES = """LAB 5 (part 2): tracking MULTIPLE indistinguishable agents with a particle filter (PF) and a Kalman filter (KF)

GOAL of the lab sheet: path accuracy >= 90 % for the maximum environment (grid), the maximum number of agents and the maximum noise (sensor, movement).  Major constraints: the paths must overlap / intersect, and the number of particles of the particle filter.

WORLD.  Grid with FIXED obstacles: 25-30 % of the cells (random map, only the largest connected free region is kept, the density is adapted until the real fraction is in 25-30 %; the map never changes during a run).  K agents; each knows its own start and goal and drives to the goal with an optimal shortest-path planner (closed loop, command E/N/W/S, STAY at the goal).  The run stops when ALL agents are on their goals.
MOTION NOISE eps: commanded neighbour with probability 1 - eps, the rest shared equally by the other free neighbours.  Agents use the TRUE eps, trackers an ASSUMED eps (slider).
SENSORS: one reading per agent per step, no data loss.  'Position': (row, col) + Gaussian noise sigma (cells); needed by the KF.  '4-bit wall bits': sensor of part 1, PF only.

DATA ASSOCIATION (evidence).  The K readings of a step arrive in K slots e_1..e_K in random order; the tracker is never told which slot belongs to which agent.  Evidence in the program: (1) the log table: true vs estimated association at every step (red = wrong); (2) the estimate picture: every reading slot e_m is drawn as '+' and joined by a line to the track it was assigned to; (3) the accuracy tab: association accuracy and its curve over time (chance level = 1/K); (4) the gap between path accuracy and identity-free position accuracy = identity swaps.

PARTICLE FILTER.  N particles (hundreds to thousands); prediction with the motion model, weights from the sensor model, systematic resampling when the effective sample size < N/2.  Step 0 draws particles from the readings (importance sampling with a uniform prior).
  - factored: one particle set per agent; soft (Sinkhorn / JPDA-style) association; the displayed association is the Hungarian assignment of these probabilities.  Scales to many agents.
  - joint: a particle is a K-tuple of cells; the weight sums over ALL K! associations; K <= 4.
  - Fixed-lag smoothing (slider 'Smoothing lag'): the estimate for time t is read from the ancestry of the best particle at t + lag, which uses the later readings to repair swaps and outliers.  lag = 0 gives the pure filter.
KALMAN FILTER.  One constant-velocity filter [row col vrow vcol] per agent, position measurements, global-nearest-neighbour association (Hungarian on Mahalanobis distance + log det S), the same fixed-lag smoothing (Rauch-Tung-Striebel) so the comparison is fair.

ACCURACY.  Path accuracy = sum of matches / path length per agent, measured until the agent reaches its goal, shown as the mean over the agents; best one-to-one matching of tracks to agents (same for both filters).
LIMITS TAB.  Five sweeps (grid size, number of agents, sensor noise, movement error, number of particles); every point averages several runs on new random 25-30 % maps with intersecting paths.  Result = largest value (smallest N) that still reaches 90 %.
"""


def self_test(runs=8):
    rng = np.random.default_rng(7); cfg = dict(DEFAULT_CFG)
    print(f"Base: random 8x32 grid (25-30 % obstacles), K = 3, sigma = {cfg['level']}, eps = {cfg['eps']}, N = {cfg['N']} (factored PF), lag = {cfg['lag']}")
    for name, c in (("random 8x32, K=3", cfg), ("lab maze case 2 (K=2)", dict(cfg, case=list(LAB_CASES)[0])), ("lab maze case 3 (K=2)", dict(cfg, case=list(LAB_CASES)[1]))):
        b = batch(c, 40, rng)
        print(f"  {name:24s} PF path {b['pf']['acc']:5.1f} % (identity-free {b['pf']['pos']:5.1f}, assoc {b['pf']['assoc']:5.1f})   KF path {b['kf']['acc']:5.1f} % (identity-free {b['kf']['pos']:5.1f}, assoc {b['kf']['assoc']:5.1f})")
    for nm in SWEEPS:
        t0 = time.time(); pts = sweep(cfg, nm, runs, rng); small = nm == "particles"
        print(f"\nSWEEP {SWEEPS[nm][0]}  ({time.time() - t0:.0f} s)")
        for v, b in pts: print(f"   {str(v):>10s}   PF {b['pf']['acc']:5.1f}   KF {b['kf']['acc']:5.1f}")
        print(f"   limit (90 %):  PF = {limit_of(pts, 'pf', smallest=small)}   KF = {limit_of(pts, 'kf', smallest=small)}")


if __name__ == "__main__":
    if "--test" in sys.argv: self_test(int(sys.argv[sys.argv.index("--test") + 1]) if len(sys.argv) > sys.argv.index("--test") + 1 else 8)
    else:
        root = tk.Tk(); App(root); root.mainloop()
