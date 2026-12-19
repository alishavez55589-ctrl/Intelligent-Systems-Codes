"""Lab 5 - Tracking multiple (indistinguishable) agents with an HMM  (tkinter + matplotlib + numpy)
Run GUI:        python multi_agent_tracking.py
Run self-test:  python multi_agent_tracking.py --test        (no GUI, prints accuracies of the 3 cases)
Install:        pip install numpy matplotlib      (Linux: sudo apt install python3-tk)

MODEL
  * Same 4x16 maze (64 cells, 22 obstacles, 42 free states). Agents A and B each KNOW their own start/goal and drive
    there with closed-loop A* (re-plan every step, command the first step E/N/W/S, STAY at the goal).
  * Motion model: commanded neighbour with prob 1-eps_m; the remaining eps_m is shared EQUALLY by the other free
    neighbours (eps_m/(n-1) each; n = 1 -> prob 1).  Agents use the TRUE eps_m, the tracker uses an ASSUMED eps_m.
  * Sensor: 4 bits [E N W S] (obstacle = 1), each bit flipped i.i.d. with Es.  16-entry table
    P(e|x) = Es^d (1-Es)^(4-d), d = number of mismatched bits.  Same Es for A and B.  No data loss.
  * Data association W_t (binary, mutually exclusive):   wx: e1 from A, e2 from B     wy: e1 from B, e2 from A
        P(e1,e2 | xA,xB,wx) = P(e1|xA) P(e2|xB)          P(e1,e2 | xA,xB,wy) = P(e1|xB) P(e2|xA)      P(wx)=P(wy)=1/2
    Over the whole run 50 % wx / 50 % wy in shuffled order (exact when the number of readings is even, else the counts differ by 1).
  * The simulation STOPS when both agents stand on their goals (T = max steps is only a safety cap).  An agent that arrived stays
    there; its path accuracy is measured only over t = 0..t_arrival (no free matches while it is parked at the goal).
  * The tracker knows: map, noise models, commands u_(t-1) of each robot (optional switch).  It does NOT know starts,
    goals, paths or which stream belongs to which agent.  Prior = uniform over all 42 x 42 = 1764 pairs.
INFERENCE (one forward-backward implementation)
  * Filtering : P(XA_t, XB_t, W_t | e_1:t, u)            = forward pass (predict MA^T F MB, update, normalise)
  * Smoothing : P(XA_k, XB_k, W_k | e_1:T, u),  k <= T    = forward x backward  (includes filtering)
  * ESTIMATED PATHS ARE ALWAYS CONNECTED (every estimated cell is a neighbour of the previous one, or the same cell at the goal):
      Smoothing = joint Viterbi path over (xA,xB) using ALL data (most likely complete path, W summed out).
      Filtering = at time t the joint Viterbi path of the data up to t only (no future data); its last cell is the estimate at t.
      Estimated W_t = argmax of P(W_t | ...).  Plain per-step marginal argmax (can jump) is kept only as reference (ea_fm / ea_sm).
  * PATH ACCURACY (same definition as the Viterbi lab): match_t = 1 if estimated cell == true cell else 0;  accuracy = sum(match) / len(path).
"""
import sys
import heapq
import warnings
from functools import lru_cache
import tkinter as tk
from tkinter import ttk
import numpy as np
import matplotlib
try:
    matplotlib.use("TkAgg")
except Exception:
    pass
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Rectangle, Circle

# ============================================================ model
MAZE = ["0000100000100010",
        "1100101101010111",
        "1000101100000110",
        "0010001000010000"]                     # 1 = obstacle, 0 = free
H, W = len(MAZE), len(MAZE[0])
DIRS = [(0, 1), (-1, 0), (0, -1), (1, 0)]       # command / bit k  <->  E, N, W, S  (global frame)
NM, STAY = "ENWS", 4
COL_A, COL_B = "#d62728", "#1f77b4"


def blocked(r, c):
    return r < 0 or r >= H or c < 0 or c >= W or MAZE[r][c] == "1"


CELLS = [(r, c) for r in range(H) for c in range(W) if not blocked(r, c)]
S = len(CELLS)                                   # 42
IDX = {rc: i for i, rc in enumerate(CELLS)}
NBD = [[IDX.get((r + dr, c + dc), -1) for dr, dc in DIRS] for r, c in CELLS]   # neighbour index in each direction
TMASK = np.array([sum(1 << k for k, (dr, dc) in enumerate(DIRS) if blocked(r + dr, c + dc)) for r, c in CELLS])
PC = np.array([0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4])                # popcount of a 4-bit number
SYM = ["(1-Es)^4", "Es(1-Es)^3", "Es^2(1-Es)^2", "Es^3(1-Es)", "Es^4"]
ROW = np.array([r for r, _ in CELLS]); COLM = np.array([c for _, c in CELLS])
assert H * W == 64 and sum(row.count("1") for row in MAZE) == 22 and S == 42

PRESETS = {      # name: (startA, goalA, startB, goalB, description)
    "1. Non-overlapping": ((2, 15), (3, 7), (0, 9), (0, 0), "A* paths share no cell"),
    "2. Overlapping": ((3, 15), (3, 3), (0, 0), (2, 10), "paths cross; both agents can be in one cell at the same time"),
    "3. Close start / goals": ((3, 13), (3, 5), (2, 12), (3, 3), "starts and goals are 1-2 cells apart, paths run side by side"),
}


def astar(a, b):
    """A* on the free cells (Manhattan heuristic, unit cost). Returns list of cell indices a..b or None."""
    h = lambda i: abs(CELLS[i][0] - CELLS[b][0]) + abs(CELLS[i][1] - CELLS[b][1])
    pq = [(h(a), 0, a)]; g = {a: 0}; par = {a: None}
    while pq:
        f, gc, i = heapq.heappop(pq)
        if i == b: break
        if gc > g[i]: continue
        for j in NBD[i]:
            if j >= 0 and gc + 1 < g.get(j, 1e9):
                g[j] = gc + 1; par[j] = i; heapq.heappush(pq, (gc + 1 + h(j), gc + 1, j))
    if b not in par: return None
    p = [b]
    while par[p[-1]] is not None: p.append(par[p[-1]])
    return p[::-1]


@lru_cache(maxsize=None)
def command(i, goal):
    """Agent's own closed-loop command: first step of the A* path from the CURRENT cell; STAY at the goal."""
    if i == goal: return STAY
    return NBD[i].index(astar(i, goal)[1])


def motion_matrices(eps):
    """M[u][i, j] = P(next=j | cur=i, command u), u = E,N,W,S,STAY.   Mn = no-command model (uniform over neighbours)."""
    M = np.zeros((5, S, S)); Mn = np.zeros((S, S))
    for i in range(S):
        free = [j for j in NBD[i] if j >= 0]; n = len(free)
        if n == 0:
            M[:, i, i] = 1; Mn[i, i] = 1; continue
        for j in free: Mn[i, j] = 1 / n
        for u in range(4):
            c = NBD[i][u]
            if c < 0: M[u, i, free] = 1 / n; continue            # blocked command (never issued by A*)
            if n == 1: M[u, i, c] = 1; continue                  # single free neighbour -> probability 1
            for j in free: M[u, i, j] = eps / (n - 1)           # eps shared equally by the OTHER free neighbours
            M[u, i, c] = 1 - eps                                  # commanded cell
        M[STAY, i, i] = 1
    return M, Mn


def sensor_table(es):
    """O[e, x] = P(e | x): the 16-entry table for every state (same table for both agents)."""
    lk = np.array([es ** d * (1 - es) ** (4 - d) for d in range(5)])
    return lk[PC[np.arange(16)[:, None] ^ TMASK[None, :]]]


def manh(a, b):
    return np.abs(ROW[a] - ROW[b]) + np.abs(COLM[a] - COLM[b])


def simulate_world(sA, gA, sB, gB, eps_m, es, Tmax, rng):
    """True world.  Runs UNTIL BOTH agents have reached their goals (or the cap Tmax).  An agent on its goal stays there (STAY).
    tA / tB = first time step at which A / B stands on its goal -> path accuracy is measured over t = 0..tA (resp. tB) only.
    Noisy sensors, hypothesis sequence 50 % wx / 50 % wy in random (shuffled) order."""
    M, _ = motion_matrices(eps_m)
    xa, xb, ua, ub = [sA], [sB], [], []
    tA = 0 if sA == gA else None; tB = 0 if sB == gB else None
    while len(ua) < Tmax and (tA is None or tB is None):
        ca, cb = command(xa[-1], gA), command(xb[-1], gB); ua.append(ca); ub.append(cb)
        xa.append(int(rng.choice(S, p=M[ca][xa[-1]]))); xb.append(int(rng.choice(S, p=M[cb][xb[-1]])))
        t = len(ua)
        if tA is None and xa[-1] == gA: tA = t
        if tB is None and xb[-1] == gB: tB = t
    T = len(ua); tA = T if tA is None else tA; tB = T if tB is None else tB      # (cap reached before arrival)
    n = T + 1; nx = n // 2 + (n % 2) * int(rng.random() < 0.5)
    w = np.array([0] * nx + [1] * (n - nx)); rng.shuffle(w)                      # 0 = wx, 1 = wy, shuffled
    flip = lambda x: int(TMASK[x] ^ sum(int(rng.random() < es) << k for k in range(4)))   # i.i.d. bit flips
    ea = [flip(x) for x in xa]; eb = [flip(x) for x in xb]                       # each agent's own 4-bit reading
    e1 = [ea[t] if w[t] == 0 else eb[t] for t in range(n)]                       # wx: e1<-A, e2<-B ; wy: e1<-B, e2<-A
    e2 = [eb[t] if w[t] == 0 else ea[t] for t in range(n)]
    return dict(T=T, tA=tA, tB=tB, xa=np.array(xa), xb=np.array(xb), ua=ua, ub=ub, w=w, ea=ea, eb=eb, e1=e1, e2=e2,
                es=es, planA=astar(sA, gA), planB=astar(sB, gB), sA=sA, gA=gA, sB=sB, gB=gB)


def viterbi_joint(Lik, mats, T):
    """Joint Viterbi over the PAIR (xA, xB) (W summed out in Lik).  Transition = M_A (x) M_B, done as two max-stages (over xA,
    then over xB) instead of one 1764x1764 matrix.  Every step of a result is a legal move -> the path is connected.
    Returns the complete path (data 0..T) and, for the filtering view, the best path of every prefix 0..t (data up to t only)."""
    with np.errstate(divide="ignore"):
        lL = [np.log(l) for l in Lik]
        delta = lL[0].copy(); deltas = [delta]; psa = [None] * (T + 1); psb = [None] * (T + 1)
        for t in range(1, T + 1):
            MA, MB = mats(t - 1); lA, lB = np.log(MA), np.log(MB)
            c1 = delta[:, None, :] + lA[:, :, None]                 # (a, a', b)
            psa[t] = c1.argmax(0); tmp = c1.max(0)                  # tmp[a', b]
            c2 = tmp[:, :, None] + lB[None, :, :]                   # (a', b, b')
            psb[t] = c2.argmax(1); delta = c2.max(1) + lL[t]        # delta[a', b']
            delta -= delta.max(); deltas.append(delta)              # avoid under-flow

    def back(t):                                                    # best path of the data 0..t
        a, b = np.unravel_index(int(deltas[t].argmax()), deltas[t].shape); pa = np.zeros(t + 1, int); pb = np.zeros(t + 1, int)
        pa[t], pb[t] = a, b
        for k in range(t, 0, -1):
            bp = psb[k][a, b]; ap = psa[k][a, bp]; a, b = int(ap), int(bp); pa[k - 1], pb[k - 1] = a, b
        return pa, pb
    prefixes = [back(t) for t in range(T + 1)]
    return prefixes[T][0], prefixes[T][1], prefixes


def track(world, es, eps_assumed, use_u=True):
    """Forward-backward over the joint state (xA, xB) and hypothesis W_t.  Forward = filtering, forward x backward = smoothing."""
    T = world["T"]; O = sensor_table(es); M, Mn = motion_matrices(eps_assumed)
    mats = (lambda t: (M[world["ua"][t]], M[world["ub"][t]])) if use_u else (lambda t: (Mn, Mn))
    F = [None] * (T + 1); G = [None] * (T + 1); Lik = [None] * (T + 1)
    for t in range(T + 1):
        if t == 0: Fp = np.full((S, S), 1 / (S * S))                 # system does not know the start: uniform prior
        else:
            MA, MB = mats(t - 1); Fp = MA.T @ F[t - 1] @ MB            # predict:  M_A^T F M_B
        p1, p2 = O[world["e1"][t]], O[world["e2"][t]]                # 42-vectors P(e1|x), P(e2|x)
        Lx, Ly = np.outer(p1, p2), np.outer(p2, p1)                  # wx: P(e1|xA)P(e2|xB) ; wy: P(e1|xB)P(e2|xA)
        Gx, Gy = 0.5 * Lx * Fp, 0.5 * Ly * Fp; Z = Gx.sum() + Gy.sum()   # P(w)=1/2 each
        if Z <= 0: Gx, Gy, Z = 0.5 * Fp, 0.5 * Fp, Fp.sum()
        G[t] = (Gx / Z, Gy / Z); F[t] = (Gx + Gy) / Z; Lik[t] = 0.5 * (Lx + Ly)
    pw_f = np.array([[g[0].sum(), g[1].sum()] for g in G])           # P(W_t | e_1:t)
    b = np.ones((S, S)); Bk = [None] * (T + 1); Bk[T] = b
    for k in range(T - 1, -1, -1):                                   # backward pass: b_k = MA (Lik_k+1 o b_k+1) MB^T
        MA, MB = mats(k); b = MA @ (Lik[k + 1] * b) @ MB.T; b = b / b.max(); Bk[k] = b
    pa_f = np.array([f.sum(1) for f in F]); pb_f = np.array([f.sum(0) for f in F])    # marginals of the joint belief
    pa_s = np.zeros((T + 1, S)); pb_s = np.zeros((T + 1, S)); pw_s = np.zeros((T + 1, 2))
    for k in range(T + 1):
        sm = F[k] * Bk[k]; sm /= sm.sum(); pa_s[k] = sm.sum(1); pb_s[k] = sm.sum(0)
        wx, wy = (G[k][0] * Bk[k]).sum(), (G[k][1] * Bk[k]).sum(); pw_s[k] = (wx, wy) / (wx + wy)
    r = dict(pa_f=pa_f, pb_f=pb_f, pa_s=pa_s, pb_s=pb_s, pw_f=pw_f, pw_s=pw_s)
    for key in ("pa_f", "pb_f", "pa_s", "pb_s"): r["e" + key[1] + "_" + key[-1] + "m"] = r[key].argmax(1)   # reference: plain marginal argmax
    r["ea_s"], r["eb_s"], r["pf"] = viterbi_joint(Lik, mats, T)             # smoothing path = joint Viterbi (connected)
    r["ea_f"] = np.array([q[0][-1] for q in r["pf"]]); r["eb_f"] = np.array([q[1][-1] for q in r["pf"]])   # filtering estimate at t = last cell
    r["hw_f"] = pw_f.argmax(1); r["hw_s"] = pw_s.argmax(1)                  # estimated hypothesis
    return r


def accuracy(world, r):
    """Path accuracy (%) = sum of matches / path length (match = 1 if estimated cell == true cell, else 0), same as the Viterbi lab.
    A is measured over t = 0..tA, B over t = 0..tB (until its goal); hypothesis accuracy over all T+1 readings."""
    LA, LB = world["tA"] + 1, world["tB"] + 1
    a = lambda e, x, L: float((np.asarray(e)[:L] == np.asarray(x)[:L]).sum() / L * 100)
    return dict(A_f=a(r["ea_f"], world["xa"], LA), B_f=a(r["eb_f"], world["xb"], LB), W_f=a(r["hw_f"], world["w"], world["T"] + 1),
                A_s=a(r["ea_s"], world["xa"], LA), B_s=a(r["eb_s"], world["xb"], LB), W_s=a(r["hw_s"], world["w"], world["T"] + 1),
                A_fm=a(r["ea_fm"], world["xa"], LA), B_fm=a(r["eb_fm"], world["xb"], LB),      # reference: plain marginal argmax
                A_sm=a(r["ea_sm"], world["xa"], LA), B_sm=a(r["eb_sm"], world["xb"], LB))


def errors(world, r, pad=None):
    """Manhattan error vs time (4 curves: A filt, B filt, A smooth, B smooth); NaN after the agent reached its goal."""
    N = max(world["T"] + 1, pad or 0); out = np.full((4, N), np.nan)
    for k, (e, x, L) in enumerate(((r["ea_f"], world["xa"], world["tA"] + 1), (r["eb_f"], world["xb"], world["tB"] + 1),
                                   (r["ea_s"], world["xa"], world["tA"] + 1), (r["eb_s"], world["xb"], world["tB"] + 1))):
        out[k, :L] = manh(e[:L], x[:L])
    return out


KEYS = ("A_f", "B_f", "W_f", "A_s", "B_s", "W_s")
XKEYS = ("A_fm", "B_fm", "A_sm", "B_sm")


def batch_stats(sel, em, ea, es, Tmax, use_u, n, rng, progress=None):
    """Mean accuracies and mean Manhattan-error-vs-time over n independent random simulations (each stops at the goals)."""
    tot = np.zeros(10); errs = []; ov = ta = tb = 0.0
    for i in range(n):
        w = simulate_world(*sel, em, es, Tmax, rng); r = track(w, es, ea, use_u); a = accuracy(w, r)
        tot += [a[k] for k in KEYS + XKEYS]; errs.append(errors(w, r, pad=Tmax + 1))
        ov += float((w["xa"] == w["xb"]).mean() * 100); ta += w["tA"]; tb += w["tB"]
        if progress and i % 10 == 0: progress(i, n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); err = np.nanmean(np.array(errs), axis=0)      # mean over the runs still en route
    out = dict(zip(KEYS + XKEYS, tot / n)); out.update(n=n, err=err, T=Tmax, overlap=ov / n, tA=ta / n, tB=tb / n)
    return out


def self_test(n=100):
    """Headless sanity check: accuracies of the three cases (filtering vs smoothing), true eps = assumed eps = 0.2, Es = 0.1."""
    rng = np.random.default_rng(1)
    print(f"Self-test: Tmax = 60 (run stops when both agents are at their goals), eps_m = 0.2 (assumed 0.2), Es = 0.1, mean of {n} runs")
    print(f"{'case':24s} {'u':8s}| {'tA':>5s} {'tB':>5s} | {'A filt':>7s} {'B filt':>7s} {'W filt':>7s} | {'A smooth':>8s} {'B smooth':>8s} {'W smooth':>8s} | same-cell % | reference: plain marginal argmax (A/B filt, A/B smooth)")
    for name, (sa, ga, sb, gb, _) in PRESETS.items():
        sel = (IDX[sa], IDX[ga], IDX[sb], IDX[gb])
        for use_u in (True, False):
            b = batch_stats(sel, 0.2, 0.2, 0.1, 60, use_u, n, rng)
            print(f"{name:24s} {'known' if use_u else 'unknown':8s}| {b['tA']:5.1f} {b['tB']:5.1f} | {b['A_f']:7.1f} {b['B_f']:7.1f} {b['W_f']:7.1f} | "
                  f"{b['A_s']:8.1f} {b['B_s']:8.1f} {b['W_s']:8.1f} | {b['overlap']:5.1f}       | "
                  f"{b['A_fm']:.1f}/{b['B_fm']:.1f}  {b['A_sm']:.1f}/{b['B_sm']:.1f}")


# ============================================================ drawing (module level)
def fs(i):
    return f"#{i + 1} (r{CELLS[i][0]},c{CELLS[i][1]})"


def bs(m):
    return " ".join(str((m >> k) & 1) for k in range(4))


def draw_base(ax):
    ax.clear(); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_aspect("equal"); ax.axis("off")
    for r in range(H):
        for c in range(W):
            if MAZE[r][c] == "1": ax.add_patch(Rectangle((c, r), 1, 1, fc="#555555", ec="#999999", lw=.5))
            else:
                ax.add_patch(Rectangle((c, r), 1, 1, fc="white", ec="#999999", lw=.5))
                ax.text(c + .05, r + .05, str(IDX[(r, c)] + 1), fontsize=5, color="#999999", va="top")


def poly(ax, path, col, dy, ls, lw=2.0, ms=3, alpha=1.0):
    ax.plot([CELLS[i][1] + .5 for i in path], [CELLS[i][0] + .5 + dy for i in path], ls, color=col, lw=lw,
            marker="o" if ms else None, ms=ms, alpha=alpha)


def poly_broken(ax, path, col, dy, ls, lw=2.0, ms=3):
    """Like poly, but the line is broken wherever two consecutive cells are not neighbours."""
    seg = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        if abs(CELLS[a][0] - CELLS[b][0]) + abs(CELLS[a][1] - CELLS[b][1]) <= 1: seg.append(b)
        else: poly(ax, seg, col, dy, ls, lw, ms); seg = [b]
    poly(ax, seg, col, dy, ls, lw, ms)


def agent(ax, i, letter, col, dx=0.0, ring=False):
    r, c = CELLS[i]
    ax.add_patch(Circle((c + .5 + dx, r + .5), .24, fc="none" if ring else col, ec=col, lw=2.2))
    ax.text(c + .5 + dx, r + .5, letter, color=col if ring else "white", ha="center", va="center", fontsize=8, fontweight="bold")


def draw_start_goal(ax, w):
    for s_, g_, col in ((w["sA"], w["gA"], COL_A), (w["sB"], w["gB"], COL_B)):
        r, c = CELLS[s_]; ax.add_patch(Rectangle((c + .25, r + .25), .5, .5, fc=col, ec="none", alpha=.35))
        r, c = CELLS[g_]; ax.plot(c + .5, r + .5, "*", color=col, ms=15, alpha=.8)


def draw_gt(ax, w, t):
    """Ground truth: start (square), goal (star), planned A* path (dotted), travelled path (solid), current position."""
    draw_base(ax); draw_start_goal(ax, w)
    poly(ax, w["planA"], COL_A, -.12, ":", lw=1, ms=0, alpha=.5); poly(ax, w["planB"], COL_B, .12, ":", lw=1, ms=0, alpha=.5)
    poly(ax, w["xa"][:t + 1], COL_A, -.12, "-"); poly(ax, w["xb"][:t + 1], COL_B, .12, "-")
    same = w["xa"][t] == w["xb"][t]
    agent(ax, w["xa"][t], "A", COL_A, -.2 if same else 0); agent(ax, w["xb"][t], "B", COL_B, .2 if same else 0)
    ax.set_title(f"GROUND TRUTH (t = {t}): A {fs(w['xa'][t])}   B {fs(w['xb'][t])}" + ("   [same cell]" if same else "")
                 + "     dotted = planned A* path, star = goal, square = start", fontsize=8)


def draw_est(ax, w, r, t, mode):
    """Estimate: belief shading, estimated path (dashed, always connected), estimated position (ring), true position (black x).
    Smoothing: Viterbi path of ALL data.  Filtering: Viterbi path of the data up to t.  An agent that reached its goal stops there."""
    k = "s" if mode else "f"; pa, pb = r["pa_" + k][t], r["pb_" + k][t]
    tA_, tB_ = min(t, w["tA"]), min(t, w["tB"])
    pA, pB = (r["ea_s"][:tA_ + 1], r["eb_s"][:tB_ + 1]) if mode else (r["pf"][t][0][:tA_ + 1], r["pf"][t][1][:tB_ + 1])
    draw_base(ax)
    for i, (rr, cc) in enumerate(CELLS):
        for p, col in ((pa, COL_A), (pb, COL_B)):
            ax.add_patch(Rectangle((cc, rr), 1, 1, fc=col, ec="none", alpha=float(p[i] / max(p.max(), 1e-12) * .45)))
    poly(ax, pA, COL_A, -.12, "--", lw=1.6, ms=2); poly(ax, pB, COL_B, .12, "--", lw=1.6, ms=2)
    for x in (w["xa"][t], w["xb"][t]):
        ax.plot(CELLS[x][1] + .5, CELLS[x][0] + .5, "x", color="k", ms=6, mew=1.5)
    same = pA[-1] == pB[-1]
    agent(ax, pA[-1], "A", COL_A, -.2 if same else 0, True); agent(ax, pB[-1], "B", COL_B, .2 if same else 0, True)
    ax.set_title(f"ESTIMATE ({'smoothing = Viterbi path, all data' if mode else 'filtering = Viterbi path, data up to t'}):  A {fs(pA[-1])} P={pa[pA[-1]]:.2f}   "
                 f"B {fs(pB[-1])} P={pb[pB[-1]]:.2f}     shade = belief, dashed = estimated (connected) path, x = true position", fontsize=8)


# ============================================================ GUI
class App:
    def __init__(s, root):
        s.root = root; s.w = None; s.r = None; s.acc = None; s.batch = None; s.t = 0; s.job = None; s.lock = False
        root.title("Lab 5 - Tracking multiple indistinguishable agents (HMM filtering + smoothing)"); root.geometry("1400x880")
        s.build_top()
        nb = ttk.Notebook(root); nb.pack(fill="both", expand=True, padx=4, pady=2)
        p1, p4, p2, p3 = ttk.Frame(nb), ttk.Frame(nb), ttk.Frame(nb), ttk.Frame(nb)
        nb.add(p1, text="  Tracking (animation)  "); nb.add(p4, text="  Truth vs estimate (path comparison)  ")
        nb.add(p2, text="  Path accuracy / results  "); nb.add(p3, text="  Model tables  ")
        s.build_t1(p1); s.build_t4(p4); s.build_t2(p2); s.build_t3(p3)
        s.on_scenario()

    # ---------- parameter bar
    def build_top(s):
        top = ttk.LabelFrame(s.root, text="Scenario and parameters"); top.pack(fill="x", padx=6, pady=2)
        names = [f"({r},{c})" for r, c in CELLS]
        r0 = ttk.Frame(top); r0.pack(fill="x")
        ttk.Label(r0, text=" Case:").pack(side="left")
        s.v_scn = tk.StringVar(value=list(PRESETS)[1])
        cb = ttk.Combobox(r0, textvariable=s.v_scn, state="readonly", width=22, values=list(PRESETS) + ["4. Custom"])
        cb.pack(side="left", padx=4); cb.bind("<<ComboboxSelected>>", lambda e: s.on_scenario())
        s.cbs = {}
        for key, txt in (("sA", "A start"), ("gA", "A goal"), ("sB", "B start"), ("gB", "B goal")):
            ttk.Label(r0, text=txt).pack(side="left", padx=(8, 2))
            c = ttk.Combobox(r0, values=names, state="readonly", width=7); c.pack(side="left"); s.cbs[key] = c
            c.bind("<<ComboboxSelected>>", lambda e: s.v_scn.set("4. Custom"))     # picking a cell by hand = custom case
        s.v_u = tk.BooleanVar(value=True)
        ttk.Checkbutton(r0, text="Tracker knows commands u", variable=s.v_u).pack(side="left", padx=10)
        s.scn_lbl = ttk.Label(r0, text=""); s.scn_lbl.pack(side="left", padx=6)
        r1 = ttk.Frame(top); r1.pack(fill="x")
        s.v_em = tk.DoubleVar(value=0.2); s.v_ea = tk.DoubleVar(value=0.2); s.v_es = tk.DoubleVar(value=0.1)
        s.v_T = tk.IntVar(value=60); s.v_dl = tk.IntVar(value=350); s.v_nb = tk.IntVar(value=100)
        pct = lambda v: f"{v * 100:.0f} %"
        for txt, var, lo, hi, res, fmt in (("Agents' movement error ε (true)", s.v_em, 0.1, 0.3, 0.01, pct),
                                           ("Tracker's assumed ε", s.v_ea, 0.05, 0.5, 0.01, pct),
                                           ("Sensor noise Es", s.v_es, 0.01, 0.5, 0.01, lambda v: f"{v:.2f}"),
                                           ("T = max steps (run stops at goals)", s.v_T, 30, 120, 1, lambda v: f"{int(v)}"),
                                           ("Animation delay (ms)", s.v_dl, 80, 1000, 10, lambda v: f"{int(v)}"),
                                           ("Batch runs", s.v_nb, 20, 300, 10, lambda v: f"{int(v)}")):
            f = ttk.Frame(r1); f.pack(side="left", padx=5)
            lab = tk.StringVar(); ttk.Label(f, textvariable=lab, font=("TkDefaultFont", 8)).pack(anchor="w")
            var.trace_add("write", lambda *a, v=var, l=lab, t_=txt, fm=fmt: (l.set(f"{t_} = {fm(v.get())}"), s.on_param()))
            tk.Scale(f, from_=lo, to=hi, resolution=res, orient="horizontal", variable=var, length=125, sliderlength=13,
                     width=9, font=("TkDefaultFont", 8), showvalue=False).pack()
            var.set(var.get())                                                      # initialise the label text
        bf = ttk.Frame(r1); bf.pack(side="left", padx=10)
        ttk.Button(bf, text="Run (new random sim)", command=s.run).pack(side="left", padx=3)
        ttk.Button(bf, text="Batch statistics", command=s.run_batch).pack(side="left", padx=3)

    def on_param(s):
        if hasattr(s, "tmot"): s.refresh_model()                                    # keep the model tables in sync with sliders

    def on_scenario(s):
        name = s.v_scn.get()
        if name in PRESETS:
            sa, ga, sb, gb, desc = PRESETS[name]
            for key, rc in zip(("sA", "gA", "sB", "gB"), (sa, ga, sb, gb)): s.cbs[key].current(IDX[rc])
            s.scn_lbl.config(text=desc)
        else:
            for key, i in zip(("sA", "gA", "sB", "gB"), (0, 10, 20, 30)):
                if s.cbs[key].current() < 0: s.cbs[key].current(i)
            s.scn_lbl.config(text="custom: choose any start/goal cells (same connected region)")

    # ---------- tab 1: animation
    def build_t1(s, p):
        L = ttk.Frame(p); L.pack(side="left", fill="both", padx=4, pady=4)
        R = ttk.Frame(p); R.pack(side="left", fill="both", expand=True, padx=4, pady=4)
        s.fig = Figure(figsize=(8.0, 4.7), dpi=80); s.ax1 = s.fig.add_axes([0.01, 0.53, 0.98, 0.42]); s.ax2 = s.fig.add_axes([0.01, 0.03, 0.98, 0.42])
        s.cv = FigureCanvasTkAgg(s.fig, L); s.cv.get_tk_widget().pack(fill="x")
        bar = ttk.Frame(L); bar.pack(fill="x", pady=2)
        ttk.Label(bar, text=" t").pack(side="left")
        s.tsc = tk.Scale(bar, from_=0, to=35, orient="horizontal", length=330, sliderlength=13, width=9, command=s.on_t)
        s.tsc.pack(side="left", padx=4)
        ttk.Button(bar, text="<", width=3, command=lambda: s.step(-1)).pack(side="left")
        ttk.Button(bar, text=">", width=3, command=lambda: s.step(1)).pack(side="left")
        s.bplay = ttk.Button(bar, text="Play", width=7, command=s.play); s.bplay.pack(side="left", padx=4)
        s.v_mode = tk.IntVar(value=1)
        for k, txt in enumerate(["Filtering (Viterbi path of data up to t)", "Smoothing (Viterbi path of all data)"]):
            ttk.Radiobutton(bar, text=txt, variable=s.v_mode, value=k, command=s.on_mode).pack(side="left", padx=4)
        s.info = tk.Label(L, text="Press 'Run (new random sim)'.", justify="left", anchor="w", wraplength=780, bg="#eeeeee", padx=6, pady=4,
                          font=("TkDefaultFont", 9))
        s.info.pack(fill="x", pady=3)
        ttk.Label(R, text="Hypothesis log (W_t at every time step):  wx = e1 from A, e2 from B   |   wy = e1 from B, e2 from A").pack(anchor="w")
        cols = ("t", "e1", "e2", "true W", "P(wx) filt", "est W filt", "P(wx) smooth", "est W smooth", "filt ok", "smooth ok")
        fr = ttk.Frame(R); fr.pack(fill="both", expand=True)
        s.log = ttk.Treeview(fr, columns=cols, show="headings", height=24)
        for c, wd in zip(cols, (35, 70, 70, 55, 75, 70, 85, 85, 55, 65)):
            s.log.heading(c, text=c); s.log.column(c, width=wd, anchor="center")
        sb = ttk.Scrollbar(fr, orient="vertical", command=s.log.yview); s.log.configure(yscrollcommand=sb.set)
        s.log.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y")
        s.log.tag_configure("bad", background="#ffd0d0"); s.log.bind("<<TreeviewSelect>>", s.on_row)   # selected row = current t

    # ---------- tab 2: accuracy
    def build_t2(s, p):
        top = ttk.Frame(p); top.pack(fill="x", padx=6, pady=6)
        cols = ("Method", "Agent A path accuracy", "Agent B path accuracy", "Hypothesis accuracy")
        s.tacc = ttk.Treeview(top, columns=cols, show="headings", height=4)
        for c, wd in zip(cols, (230, 190, 190, 170)): s.tacc.heading(c, text=c); s.tacc.column(c, width=wd, anchor="center")
        s.tacc.pack(side="left")
        s.acc_lbl = tk.Label(top, text="", justify="left", anchor="w", bg="#eeeeee", padx=8, pady=4, wraplength=520)
        s.acc_lbl.pack(side="left", padx=12, fill="x")
        s.fig2 = Figure(figsize=(13, 5.2), dpi=80); s.cv2 = FigureCanvasTkAgg(s.fig2, p); s.cv2.get_tk_widget().pack(fill="both", expand=True)

    # ---------- tab 4: truth vs estimate (path comparison, same definition as the Viterbi lab: 1 = same, 0 = differ)
    def build_t4(s, p):
        sw = ttk.Frame(p); sw.pack(fill="x", padx=6, pady=(4, 0))                 # same switch as in the tracking tab (shared variable)
        ttk.Label(sw, text="Estimate shown:").pack(side="left")
        for k, txt in enumerate(["Filtering (Viterbi path of data up to t)", "Smoothing (Viterbi path of all data)"]):
            ttk.Radiobutton(sw, text=txt, variable=s.v_mode, value=k, command=s.on_mode).pack(side="left", padx=6)
        s.fig3 = Figure(figsize=(12.5, 3.1), dpi=80); s.ax3 = s.fig3.add_axes([0.01, 0.02, 0.98, 0.88])
        s.cv3 = FigureCanvasTkAgg(s.fig3, p); s.cv3.get_tk_widget().pack(fill="x", padx=4, pady=2)
        s.cmp_lbl = tk.Label(p, text="Press 'Run (new random sim)'.", justify="left", anchor="w", bg="#eeeeee", padx=8, pady=4,
                             wraplength=1300, font=("TkDefaultFont", 9))
        s.cmp_lbl.pack(fill="x", padx=6, pady=2)
        cols = ("t", "true A", "estimated A", "A match", "true B", "estimated B", "B match")
        fr = ttk.Frame(p); fr.pack(fill="both", expand=True, padx=6, pady=2)
        s.tcmp = ttk.Treeview(fr, columns=cols, show="headings", height=12)
        for c, wd in zip(cols, (50, 160, 160, 80, 160, 160, 80)): s.tcmp.heading(c, text=c); s.tcmp.column(c, width=wd, anchor="center")
        sb = ttk.Scrollbar(fr, orient="vertical", command=s.tcmp.yview); s.tcmp.configure(yscrollcommand=sb.set)
        s.tcmp.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y"); s.tcmp.tag_configure("bad", background="#ffd0d0")

    def on_mode(s):
        s.fill_cmp(); s.redraw()

    def fill_cmp(s):
        if not s.w: return
        w, r = s.w, s.r; m = s.v_mode.get(); k = "s" if m else "f"; nm = "Smoothing" if m else "Filtering"
        ea, eb = r["ea_" + k], r["eb_" + k]; LA, LB = w["tA"] + 1, w["tB"] + 1
        mA = (ea[:LA] == w["xa"][:LA]).astype(int); mB = (eb[:LB] == w["xb"][:LB]).astype(int)
        s.cmp_lbl.config(text=(
            f"{nm}.  A reaches its goal at t = {w['tA']} (path = {LA} steps), B at t = {w['tB']} (path = {LB} steps); the run stops when both are at their goals (T = {w['T']}).\n"
            f"A match (1 = estimated cell equals true cell, 0 = differs):  {' '.join(map(str, mA))}\n"
            f"    sum of matches = {mA.sum()} / {LA}   ->   PATH ACCURACY A = {mA.mean() * 100:.1f} %\n"
            f"B match:  {' '.join(map(str, mB))}\n"
            f"    sum of matches = {mB.sum()} / {LB}   ->   PATH ACCURACY B = {mB.mean() * 100:.1f} %"))
        s.tcmp.delete(*s.tcmp.get_children())
        for t in range(w["T"] + 1):
            a = (fs(w["xa"][t]), fs(ea[t]), int(mA[t])) if t < LA else ("-", "-", "-")
            b = (fs(w["xb"][t]), fs(eb[t]), int(mB[t])) if t < LB else ("-", "-", "-")
            bad = (t < LA and not mA[t]) or (t < LB and not mB[t])
            s.tcmp.insert("", "end", tags=("bad",) if bad else (), values=(t, *a, *b))
        ax = s.ax3; draw_base(ax); draw_start_goal(ax, w)
        for x, e, L, col, dt, de, mm in ((w["xa"], ea, LA, COL_A, -.2, -.07, mA), (w["xb"], eb, LB, COL_B, .07, .2, mB)):
            poly(ax, x[:L], col, dt, "-", lw=2.2); poly_broken(ax, e[:L], col, de, "--", lw=1.5, ms=2)
            for t in np.where(mm == 0)[0]:
                ax.plot(CELLS[x[t]][1] + .5, CELLS[x[t]][0] + .5 + dt, "x", color="k", ms=6, mew=1.4)
        ax.set_title(f"{nm}: solid = TRUE path, dashed = ESTIMATED path (each only until its agent reaches the goal), black x = mismatch step, "
                     f"red = A, blue = B" + ("" if m else "   [filtering: line breaks where the filter revised its estimate]"), fontsize=9)
        s.cv3.draw_idle()

    # ---------- tab 3: model tables
    def build_t3(s, p):
        names = [fs(i) for i in range(S)]
        L = ttk.LabelFrame(p, text="Sensor model P(e | X): 16x1 table of one state (same for A and B)"); L.pack(side="left", fill="both", padx=6, pady=6)
        tp = ttk.Frame(L); tp.pack(fill="x")
        ttk.Label(tp, text=" State:").pack(side="left")
        s.cs = ttk.Combobox(tp, values=names, state="readonly", width=16); s.cs.current(24); s.cs.pack(side="left", padx=4)
        s.cs.bind("<<ComboboxSelected>>", lambda e: s.refresh_model())
        s.sl = ttk.Label(tp, text=""); s.sl.pack(side="left", padx=6)
        fr = ttk.Frame(L); fr.pack(fill="both", expand=True)
        s.tsens = ttk.Treeview(fr, columns=("e", "d", "f", "v"), show="headings", height=17)
        for c, h_, wd in (("e", "e [E N W S]", 110), ("d", "d", 40), ("f", "P(e | X) in terms of Es", 170), ("v", "value", 90)):
            s.tsens.heading(c, text=h_); s.tsens.column(c, width=wd, anchor="center")
        s.tsens.pack(fill="both", expand=True); s.tsens.tag_configure("true", background="#cfd8ff")
        R = ttk.LabelFrame(p, text="Motion model P(next | current, command u): noise ε"); R.pack(side="left", fill="both", expand=True, padx=6, pady=6)
        tp = ttk.Frame(R); tp.pack(fill="x")
        ttk.Label(tp, text=" State:").pack(side="left")
        s.cm = ttk.Combobox(tp, values=names, state="readonly", width=16); s.cm.current(24); s.cm.pack(side="left", padx=4)
        ttk.Label(tp, text="  Command:").pack(side="left")
        s.cu = ttk.Combobox(tp, values=["E", "N", "W", "S"], state="readonly", width=4); s.cu.current(0); s.cu.pack(side="left", padx=4)
        for c in (s.cm, s.cu): c.bind("<<ComboboxSelected>>", lambda e: s.refresh_model())
        fr = ttk.Frame(R); fr.pack(fill="both", expand=True)
        s.tmot = ttk.Treeview(fr, columns=("n", "r", "p", "v"), show="headings", height=8)
        for c, h_, wd in (("n", "next state", 150), ("r", "role", 200), ("p", "probability", 170), ("v", "value (true ε)", 110)):
            s.tmot.heading(c, text=h_); s.tmot.column(c, width=wd, anchor="center")
        s.tmot.pack(fill="x")
        tk.Label(R, justify="left", anchor="w", bg="#eeeeee", padx=8, pady=6, wraplength=620, text=(
            "Joint model:  state = (X_A, X_B), 42 x 42 = 1764 pairs, plus hypothesis W_t in {wx, wy}.\n"
            "Sensor:  P(e1,e2 | xA,xB,wx) = P(e1|xA) P(e2|xB);   P(e1,e2 | xA,xB,wy) = P(e1|xB) P(e2|xA);   P(wx) = P(wy) = 1/2.\n"
            "Filtering:  f_t(xA,xB,w) ∝ P(e1,e2 | xA,xB,w) P(w) · M_A^T f_(t-1) M_B   (M = motion matrix of each agent).\n"
            "Smoothing:  P(xA,xB,w at k | e_1:T) ∝ f_k(xA,xB,w) · b_k(xA,xB),   b_k = M_A (Lik_(k+1) ∘ b_(k+1)) M_B^T.\n"
            "Estimated paths are always connected: Smoothing = joint Viterbi path over (xA,xB) with all data; Filtering = joint Viterbi path of the data up to t.\n"
            "The tracker never sees starts, goals or paths; its prior is uniform over all (xA,xB) pairs.")).pack(fill="x", pady=8)
        s.refresh_model()

    def refresh_model(s):
        es = float(s.v_es.get()); i = s.cs.current()
        s.tsens.delete(*s.tsens.get_children())
        for k in range(16):
            d = int(PC[k ^ TMASK[i]])
            s.tsens.insert("", "end", tags=("true",) if d == 0 else (), values=(bs(k), d, SYM[d], f"{es ** d * (1 - es) ** (4 - d):.5f}"))
        s.sl.config(text=f"true bits = {bs(TMASK[i])},  Es = {es:.2f}")
        em = float(s.v_em.get()); i = s.cm.current(); u = s.cu.current(); s.tmot.delete(*s.tmot.get_children())
        free = [j for j in NBD[i] if j >= 0]; n = len(free); c = NBD[i][u]
        for j in free:
            if c < 0: role, p, v = "free neighbour (command blocked)", f"1/{n}", 1 / n
            elif j == c: role, p, v = "commanded cell", "1 - ε" if n > 1 else "1", (1 - em) if n > 1 else 1.0
            else: role, p, v = "other free neighbour", f"ε / {n - 1}", em / (n - 1)
            s.tmot.insert("", "end", values=(fs(j), role, p, f"{v:.4f}"))

    # ---------- run
    def selection(s):
        sel = [s.cbs[k].current() for k in ("sA", "gA", "sB", "gB")]
        if min(sel) < 0: s.info.config(text="Please select all start / goal cells."); return None
        if astar(sel[0], sel[1]) is None or astar(sel[2], sel[3]) is None:
            s.info.config(text="No path between a start and its goal (different regions). Choose other cells."); return None
        return sel

    def run(s):
        s.stop(); sel = s.selection()
        if sel is None: return
        T = int(s.v_T.get())
        s.w = simulate_world(*sel, float(s.v_em.get()), float(s.v_es.get()), T, np.random.default_rng())
        s.r = track(s.w, float(s.v_es.get()), float(s.v_ea.get()), s.v_u.get()); s.acc = accuracy(s.w, s.r)
        s.tsc.config(to=s.w["T"]); s.fill_log(); s.fill_results(); s.refresh_model(); s.fill_cmp(); s.set_t(0)

    def run_batch(s):
        sel = s.selection()
        if sel is None: return
        def prog(i, n): s.acc_lbl.config(text=f"batch: {i}/{n} runs ..."); s.root.update_idletasks()
        s.batch = batch_stats(sel, float(s.v_em.get()), float(s.v_ea.get()), float(s.v_es.get()), int(s.v_T.get()),
                              s.v_u.get(), int(s.v_nb.get()), np.random.default_rng(), prog)
        s.fill_results()

    def fill_log(s):
        w, r = s.w, s.r; s.log.delete(*s.log.get_children()); nm = ("wx", "wy")
        for t in range(w["T"] + 1):
            okf, oks = r["hw_f"][t] == w["w"][t], r["hw_s"][t] == w["w"][t]
            s.log.insert("", "end", iid=str(t), tags=() if okf and oks else ("bad",),
                         values=(t, bs(w["e1"][t]), bs(w["e2"][t]), nm[w["w"][t]], f"{r['pw_f'][t][0]:.2f}", nm[r["hw_f"][t]],
                                 f"{r['pw_s'][t][0]:.2f}", nm[r["hw_s"][t]], "yes" if okf else "NO", "yes" if oks else "NO"))

    def fill_results(s):
        s.tacc.delete(*s.tacc.get_children())
        if s.acc:
            a = s.acc
            s.tacc.insert("", "end", values=("Filtering (this run)", f"{a['A_f']:.1f} %", f"{a['B_f']:.1f} %", f"{a['W_f']:.1f} %"))
            s.tacc.insert("", "end", values=("Smoothing (this run)", f"{a['A_s']:.1f} %", f"{a['B_s']:.1f} %", f"{a['W_s']:.1f} %"))
        if s.batch:
            b = s.batch
            s.tacc.insert("", "end", values=(f"Filtering (mean of {b['n']} runs)", f"{b['A_f']:.1f} %", f"{b['B_f']:.1f} %", f"{b['W_f']:.1f} %"))
            s.tacc.insert("", "end", values=(f"Smoothing (mean of {b['n']} runs)", f"{b['A_s']:.1f} %", f"{b['B_s']:.1f} %", f"{b['W_s']:.1f} %"))
        if s.w:
            w = s.w; dup = int((w["xa"] == w["xb"]).sum())
            s.acc_lbl.config(text=(f"PATH ACCURACY (same as the Viterbi lab) = sum of matches / path length, match = 1 if estimated cell == true cell, else 0.\n"
                                   f"A: t = 0..{w['tA']} ({w['tA'] + 1} steps, goal reached at t = {w['tA']}).  B: t = 0..{w['tB']} ({w['tB'] + 1} steps).  "
                                   f"Hypothesis accuracy over all {w['T'] + 1} readings.\n"
                                   f"Steps with A and B in the same cell: {dup}.  wx steps: {int((w['w'] == 0).sum())}, wy steps: {int((w['w'] == 1).sum())}."))
        s.draw_results()

    def draw_results(s):
        if not s.w: return
        w, r = s.w, s.r; s.fig2.clear(); T = w["T"]; t = np.arange(T + 1)
        a1 = s.fig2.add_subplot(131); a2 = s.fig2.add_subplot(132); a3 = s.fig2.add_subplot(133)
        labels = ["A filt", "B filt", "W filt", "A smooth", "B smooth", "W smooth"]
        x = np.arange(6); cols = ["#d62728", "#1f77b4", "#7f7f7f"] * 2
        a1.bar(x - .2, [s.acc[k] for k in KEYS], .4, color=cols, label="this run")
        if s.batch: a1.bar(x + .2, [s.batch[k] for k in KEYS], .4, color=cols, alpha=.45, label=f"mean of {s.batch['n']} runs")
        a1.set_xticks(x); a1.set_xticklabels(labels, rotation=30, fontsize=8); a1.set_ylim(0, 105); a1.set_ylabel("accuracy (%)")
        a1.grid(alpha=.3, axis="y"); a1.set_title("Path accuracy of A, B (until goal) and hypothesis accuracy W", fontsize=10); a1.legend(fontsize=8, loc="lower right")
        e = errors(w, r)
        sty = (("A filtering", COL_A, "-"), ("B filtering", COL_B, "-"), ("A smoothing", COL_A, "--"), ("B smoothing", COL_B, "--"))
        for row, (lab, col, ls) in zip(e, sty): a2.plot(t, row, ls, color=col, label=lab, lw=1.6)
        a2.axvline(w["tA"], color=COL_A, ls=":", lw=1); a2.axvline(w["tB"], color=COL_B, ls=":", lw=1)      # arrival times
        a2.set_xlabel("time step t"); a2.set_ylabel("Manhattan error (cells)"); a2.grid(alpha=.3); a2.legend(fontsize=8)
        a2.set_title("Manhattan error vs time (this run, until goal)", fontsize=10)
        if s.batch:
            b = s.batch; tb = np.arange(b["T"] + 1)
            for row, (lab, col, ls) in zip(b["err"], sty): a3.plot(tb, row, ls, color=col, label=lab, lw=1.6)
            a3.legend(fontsize=8); a3.set_title(f"Mean Manhattan error vs time ({b['n']} runs)", fontsize=10)
        else:
            a3.text(.5, .5, "press 'Batch statistics'", ha="center", va="center", transform=a3.transAxes); a3.set_title("Mean over N batch runs", fontsize=10)
        a3.set_xlabel("time step t"); a3.set_ylabel("mean Manhattan error (cells)"); a3.grid(alpha=.3)
        s.fig2.tight_layout(); s.cv2.draw_idle()

    # ---------- animation
    def set_t(s, t):
        s.t = t; s.lock = True; s.tsc.set(t); s.lock = False; s.redraw()
        s.log.selection_set(str(t)); s.log.see(str(t))                             # highlight the current row

    def redraw(s):
        if not s.w: return
        t, w, r, m = s.t, s.w, s.r, s.v_mode.get()
        draw_gt(s.ax1, w, t); draw_est(s.ax2, w, r, t, m); s.cv.draw_idle()
        nm = ("wx", "wy"); k = "s" if m else "f"; pw = r["pw_" + k][t]
        src = ("e1 <- A, e2 <- B", "e1 <- B, e2 <- A")[w["w"][t]]
        cmd = "" if t == 0 else f"commands u(t-1): A -> {'ENWS'[w['ua'][t - 1]] if w['ua'][t - 1] < 4 else 'stay'},  B -> {'ENWS'[w['ub'][t - 1]] if w['ub'][t - 1] < 4 else 'stay'}\n"
        s.info.config(text=(f"t = {t}      {cmd}"
                            f"sensor data received:  e1 = {bs(w['e1'][t])},  e2 = {bs(w['e2'][t])}   (true hypothesis: {nm[w['w'][t]]}: {src})\n"
                            f"posterior hypothesis ({'smoothing' if m else 'filtering'}):  P(wx) = {pw[0]:.3f},  P(wy) = {pw[1]:.3f}  ->  estimated {nm[int(pw.argmax())]}"
                            f"  {'(correct)' if pw.argmax() == w['w'][t] else '(WRONG)'}\n"
                            f"agents' own readings: A = {bs(w['ea'][t])}, B = {bs(w['eb'][t])}   (the tracker cannot see which is which)\n"
                            f"A: {'at its goal since t = %d (stopped)' % w['tA'] if t >= w['tA'] else 'on its way'}     "
                            f"B: {'at its goal since t = %d (stopped)' % w['tB'] if t >= w['tB'] else 'on its way'}"
                            + ("\nt = 0: belief = UNIFORM prior (1/1764 on every (xA,xB) pair) updated with the first readings" if t == 0 else "")))

    def on_t(s, v):
        if s.w and not s.lock: s.set_t(int(float(v)))

    def on_row(s, ev):
        sel = s.log.selection()
        if s.w and sel and int(sel[0]) != s.t: s.set_t(int(sel[0]))

    def step(s, d):
        if s.w: s.set_t(min(s.w["T"], max(0, s.t + d)))

    def play(s):
        if not s.w: return
        if s.job: return s.stop()
        if s.t >= s.w["T"]: s.set_t(0)
        s.bplay.config(text="Pause"); s.tick()

    def tick(s):
        if s.t >= s.w["T"]: return s.stop()
        s.set_t(s.t + 1); s.job = s.root.after(int(s.v_dl.get()), s.tick)

    def stop(s):
        if s.job: s.root.after_cancel(s.job)
        s.job = None; s.bplay.config(text="Play")


if __name__ == "__main__":
    if "--test" in sys.argv:
        self_test(int(sys.argv[sys.argv.index("--test") + 1]) if len(sys.argv) > sys.argv.index("--test") + 1 else 100)
    else:
        root = tk.Tk()
        App(root)
        root.mainloop()
