"""
Switching Kalman Filter vs ordinary Kalman Filter - 12-state quadcopter lab.

Usage:
  python skf_quadcopter.py                       # default run, saves PNGs + prints results
  python skf_quadcopter.py --rmult 8             # sensor noise R -> 8R
  python skf_quadcopter.py --qh 1 --qf 2 --qt 3 --qc 1   # scale filter Q per mode
  python skf_quadcopter.py --speed 2 --aggr 3    # faster switching / stronger manoeuvres
  python skf_quadcopter.py --enhance             # table: which scenario widens the KF-vs-SKF gap
  python skf_quadcopter.py --animate             # live top-view animation window
  python skf_quadcopter.py --sweep               # R, 2R, 4R, 8R, 10R comparison table
Requires: numpy, matplotlib
"""
import argparse
import numpy as np
import matplotlib

ap = argparse.ArgumentParser()
ap.add_argument("--rmult", type=float, default=1.0, help="R multiplier (1, 2, 4, 8, 10 ...)")
ap.add_argument("--qh", type=float, default=1.0)
ap.add_argument("--qf", type=float, default=1.0)
ap.add_argument("--qt", type=float, default=1.0)
ap.add_argument("--qc", type=float, default=1.0)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--speed", type=float, default=1.0, help="mode switching speed (1=spec, 2=twice as fast)")
ap.add_argument("--aggr", type=float, default=1.0, help="manoeuvre aggressiveness (scales mode biases)")
ap.add_argument("--lag", type=int, default=0, help="mode decision lag in steps (0 = pure filter, 6 = max accuracy)")
ap.add_argument("--seq", default="H30 F40 T30 C30", help='mode sequence, e.g. "H30 F40 T30 C30" (cycle repeats)')
ap.add_argument("--enhance", action="store_true", help="compare scenarios that widen the KF/SKF gap")
ap.add_argument("--animate", action="store_true")
ap.add_argument("--sweep", action="store_true")
ap.add_argument("--show", action="store_true", help="show plot windows")
args = ap.parse_args()
if not (args.animate or args.show):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ---------------- model ----------------
N, dt, g = 160, 0.1, 9.81
MODES = ["Hover", "Forward", "Turn", "Climb"]
MCOL = ["#94a3b8", "#22c55e", "#a855f7", "#f59e0b"]
NAMES = ["x", "y", "z", "vx", "vy", "vz", "phi", "theta", "psi", "p", "q", "r"]
ALPHA = [0.98, 0.995, 0.99, 0.995]
BETA = [0.80, 0.90, 0.97, 0.90]


def make_F(a, b):
    F = np.eye(12)
    F[0, 3] = F[1, 4] = F[2, 5] = dt
    F[3, 3] = F[4, 4] = F[5, 5] = a
    F[3, 7] = g * dt
    F[4, 6] = -g * dt
    F[6, 9] = F[7, 10] = F[8, 11] = dt
    F[9, 9] = F[10, 10] = F[11, 11] = b
    return F


F_s = [make_F(a, b) for a, b in zip(ALPHA, BETA)]
b_s = [np.zeros(12) for _ in range(4)]
b_s[1][3] = 0.12   # forward: dvx
b_s[2][11] = 0.06  # turn:    dr
b_s[3][5] = 0.10   # climb:   dvz

Q_std = np.array([
    [.002, .002, .002, .02, .02, .02, .001, .001, .002, .005, .005, .005],
    [.003, .003, .003, .04, .03, .03, .002, .003, .003, .008, .008, .008],
    [.003, .003, .003, .04, .04, .03, .003, .003, .004, .01, .01, .015],
    [.003, .003, .003, .03, .03, .05, .002, .002, .003, .008, .008, .008]])
Q_true = [np.diag(s ** 2) for s in Q_std]

PI = np.array([[.90, .08, .01, .01],
               [.05, .90, .04, .01],
               [.03, .04, .90, .03],
               [.05, .02, .03, .90]])

H = np.zeros((4, 12))
H[0, 0] = H[1, 1] = H[2, 2] = H[3, 8] = 1
R0 = np.diag([0.5 ** 2, 0.5 ** 2, 0.3 ** 2, 0.05236 ** 2])

B_NOM = (0.12, 0.06, 0.10)   # nominal bias: dvx (Forward), dr (Turn), dvz (Climb)


def parse_seq(txt):
    """'H30 F40 T30 C30' -> [(0,30),(1,40),(2,30),(3,30)]  (H/F/T/C + number of steps; cycle repeats)"""
    mp = {"H": 0, "F": 1, "T": 2, "C": 3}
    out = [(mp[tok[0].upper()], int(tok[1:])) for tok in txt.replace(",", " ").split()]
    if not out or any(d < 1 for _, d in out):
        raise ValueError("bad sequence")
    return out


def set_scenario(speed=1.0, aggr=1.0, base=None):
    """speed: switching speed (1 = spec: H30 F40 T30 C30 H30; 2 = every segment half as long,
    cycle H->F->T->C repeats).  aggr: multiplies the mode biases (stronger manoeuvres)."""
    global SEQ, SWITCH
    base = base or [(0, 30), (1, 40), (2, 30), (3, 30)]
    seq, i = [], 0
    while len(seq) < N:
        m, d = base[i % len(base)]
        seq += [m] * max(3, round(d / speed))
        i += 1
    SEQ = np.array(seq[:N])
    SWITCH = [t for t in range(1, N) if SEQ[t] != SEQ[t - 1]]  # 0-based first step of new mode
    b_s[1][3], b_s[2][11], b_s[3][5] = (B_NOM[0] * aggr, B_NOM[1] * aggr, B_NOM[2] * aggr)


set_scenario()
X0 = np.array([0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0], float)


# ---------------- simulation ----------------
def simulate(seed, rmult):
    rng = np.random.default_rng(seed)
    R = R0 * rmult
    x = X0.copy()
    X, Z = [x.copy()], [np.full(4, np.nan)]
    for t in range(N):
        m = SEQ[t]
        x = F_s[m] @ x + b_s[m] + rng.multivariate_normal(np.zeros(12), Q_true[m])
        z = H @ x + rng.multivariate_normal(np.zeros(4), R)
        X.append(x.copy())
        Z.append(z)
    return np.array(X), np.array(Z)


# ---------------- filters ----------------
P_INIT = np.diag([1, 1, 1, 1, 1, 1, .1, .1, .1, .1, .1, .1])


def kf_step(m, P, F, b, Q, z, R):
    mp = F @ m + b
    Pp = F @ P @ F.T + Q
    S = H @ Pp @ H.T + R
    K = Pp @ H.T @ np.linalg.inv(S)
    v = z - H @ mp
    m2 = mp + K @ v
    P2 = (np.eye(12) - K @ H) @ Pp
    P2 = (P2 + P2.T) / 2
    _, logdet = np.linalg.slogdet(S)
    loglik = -0.5 * (v @ np.linalg.solve(S, v) + logdet + 4 * np.log(2 * np.pi))
    return m2, P2, loglik


def run_kf(Z, rmult, qs):
    """Ordinary KF: always assumes Hover (F_H, Q_H)."""
    R, Q = R0 * rmult, Q_true[0] * qs[0]
    m, P = X0.copy(), P_INIT.copy()
    E = [m.copy()]
    for t in range(1, N + 1):
        m, P, _ = kf_step(m, P, F_s[0], b_s[0], Q, Z[t], R)
        E.append(m.copy())
    return np.array(E)


def run_skf(Z, rmult, qs):
    """Switching KF (IMM): each mode keeps its own Gaussian (m_j, P_j). Every step:
    mix -> per-mode predict/update -> mode posterior from likelihoods -> combine."""
    R = R0 * rmult
    Qm = [Q_true[j] * qs[j] for j in range(4)]
    ms = [X0.copy() for _ in range(4)]
    Ps = [P_INIT.copy() for _ in range(4)]
    mu = np.array([.85, .05, .05, .05])
    E, PR, LL = [X0.copy()], [mu.copy()], [np.zeros(4)]
    for t in range(1, N + 1):
        c = mu @ PI                                   # predicted mode probs
        outs, ll = [], np.zeros(4)
        for j in range(4):
            wij = PI[:, j] * mu / c[j]                # mixing weights P(s_{t-1}=i | s_t=j)
            m0 = sum(wij[i] * ms[i] for i in range(4))
            P0 = sum(wij[i] * (Ps[i] + np.outer(ms[i] - m0, ms[i] - m0)) for i in range(4))
            mj, Pj, ll[j] = kf_step(m0, P0, F_s[j], b_s[j], Qm[j], Z[t], R)
            outs.append((mj, Pj))
        ms, Ps = [o[0] for o in outs], [o[1] for o in outs]
        logw = np.log(c + 1e-300) + ll
        mu = np.exp(logw - logw.max())
        mu /= mu.sum()
        E.append(sum(mu[j] * ms[j] for j in range(4)))
        PR.append(mu.copy())
        LL.append(ll.copy())
    run_skf.ll = np.array(LL)                         # per-step mode log-likelihoods (for smoothing)
    return np.array(E), np.array(PR)


# ---------------- metrics ----------------
def rmse(E, X):
    return np.sqrt(np.mean((E[1:] - X[1:]) ** 2, axis=0))


def smooth_modes(PR, lag):
    """Fixed-lag mode smoothing: decision for step t also uses data up to t+lag (non-causal, so
    it is NOT a pure filter).  lag=0 returns the filtered probabilities unchanged."""
    if lag <= 0:
        return PR
    L = np.exp(run_skf.ll - run_skf.ll.max(axis=1, keepdims=True))
    out = PR.copy()
    for t in range(1, N + 1):
        beta = np.ones(4)
        for k in range(min(N, t + lag), t, -1):       # backward recursion from t+lag down to t+1
            beta = PI @ (L[k] * beta)
            beta /= beta.sum()
        g = PR[t] * beta
        out[t] = g / g.sum()
    return out


def mode_metrics(PR):
    pred = PR[1:].argmax(axis=1)
    acc = np.mean(pred == SEQ)
    delays = []
    for i, s in enumerate(SWITCH):
        end = SWITCH[i + 1] if i + 1 < len(SWITCH) else N
        hit = [t - s for t in range(s, end) if pred[t] == SEQ[s]]
        delays.append(hit[0] if hit else None)
    return pred, acc, delays


def run_all(seed, rmult, qs):
    X, Z = simulate(seed, rmult)
    Ekf = run_kf(Z, rmult, qs)
    Esk, PR = run_skf(Z, rmult, qs)
    return X, Z, Ekf, Esk, PR


# ---------------- plotting ----------------
def shade(ax):
    for i in range(N):
        ax.axvspan(i * dt + dt, (i + 1) * dt + dt, color=MCOL[SEQ[i]], alpha=0.12, lw=0)


def make_plots(X, Z, Ekf, Esk, PR, pred, tag):
    t = np.arange(N + 1) * dt
    zi = {0: 0, 1: 1, 2: 2, 8: 3}
    for title, idx, fname in [("A_position", [0, 1, 2], "A_position"),
                              ("B_hidden_states", [3, 4, 5, 6, 7, 8], "B_hidden"),
                              ("B2_rates", [9, 10, 11], "B2_rates")]:
        cols = 3
        rows = int(np.ceil(len(idx) / cols))
        fig, axs = plt.subplots(rows, cols, figsize=(14, 3.2 * rows), squeeze=False)
        for ax, i in zip(axs.ravel(), idx):
            shade(ax)
            ax.plot(t, X[:, i], "k", lw=2, label="True")
            if i in zi:
                ax.plot(t[1:], Z[1:, zi[i]], ".", color="gray", ms=3, label="Measured")
            ax.plot(t, Ekf[:, i], color="#e8833a", label="Ordinary KF")
            ax.plot(t, Esk[:, i], color="#2f6fed", label="SKF")
            ax.set_title(NAMES[i] + ("" if i in zi else "  (not measured)"))
            ax.set_xlabel("time (s)")
        axs[0, 0].legend(fontsize=8)
        fig.suptitle(f"{title}   [{tag}]")
        fig.tight_layout()
        fig.savefig(f"{fname}.png", dpi=130)
    fig, axs = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for j in range(4):
        axs[0].plot(t, PR[:, j], color=MCOL[j], lw=2, label=f"P({MODES[j][0]}) {MODES[j]}")
    for s in SWITCH:
        axs[0].axvline(s * dt, color="k", ls=":", lw=1)
    axs[0].set_ylabel("P(s_t | z_1:t)")
    axs[0].legend(ncol=4)
    axs[1].step(t[1:], SEQ, "k", lw=2, label="True mode")
    axs[1].step(t[1:], pred, color="#2f6fed", lw=1.5, label="SKF argmax")
    axs[1].set_yticks(range(4))
    axs[1].set_yticklabels(MODES)
    axs[1].set_xlabel("time (s)")
    axs[1].legend()
    fig.suptitle(f"C_mode_inference   [{tag}]")
    fig.tight_layout()
    fig.savefig("C_modes.png", dpi=130)


def animate(X, Z, Ekf, Esk, PR):
    fig, (ax, axp) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [2, 1]})
    allxy = np.vstack([X[:, :2], Ekf[:, :2], Esk[:, :2], Z[1:, :2]])
    ax.set_xlim(allxy[:, 0].min() - 1, allxy[:, 0].max() + 1)
    ax.set_ylim(allxy[:, 1].min() - 1, allxy[:, 1].max() + 1)
    ax.set_aspect("equal")
    ax.grid(alpha=.3)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ln_t, = ax.plot([], [], "k", lw=2.5, label="True")
    ln_m, = ax.plot([], [], ".", color="gray", ms=4, label="Measured")
    ln_k, = ax.plot([], [], color="#e8833a", label="KF")
    ln_s, = ax.plot([], [], color="#2f6fed", lw=2, label="SKF")
    dr, = ax.plot([], [], "X", ms=16, color="k")
    ax.legend(loc="upper left")
    title = ax.set_title("")
    bars = axp.barh(MODES, [0] * 4, color=MCOL)
    axp.set_xlim(0, 1)
    axp.set_title("SKF mode probabilities")

    def upd(k):
        ln_t.set_data(X[:k + 1, 0], X[:k + 1, 1])
        ln_m.set_data(Z[1:k + 1, 0], Z[1:k + 1, 1])
        ln_k.set_data(Ekf[:k + 1, 0], Ekf[:k + 1, 1])
        ln_s.set_data(Esk[:k + 1, 0], Esk[:k + 1, 1])
        dr.set_data([X[k, 0]], [X[k, 1]])
        dr.set_color(MCOL[SEQ[k - 1]] if k else MCOL[0])
        for b, p in zip(bars, PR[k]):
            b.set_width(p)
        tm = SEQ[k - 1] if k else 0
        title.set_text(f"t = {k * dt:.1f} s | true: {MODES[tm]} | SKF: {MODES[PR[k].argmax()]}")
        return ln_t, ln_m, ln_k, ln_s, dr, title, *bars

    ani = FuncAnimation(fig, upd, frames=N + 1, interval=60, blit=False, repeat=False)
    plt.show()
    return ani


# ---------------- main ----------------
def report(X, Ekf, Esk, PR):
    pred, acc, dl = mode_metrics(PR)
    rk, rs = rmse(Ekf, X), rmse(Esk, X)
    print(f"\n{'State':<7}{'KF RMSE':>10}{'SKF RMSE':>10}{'Gain':>8}")
    for i, n in enumerate(NAMES):
        print(f"{n:<7}{rk[i]:>10.4f}{rs[i]:>10.4f}{(1 - rs[i] / rk[i]) * 100:>7.0f}%")
    gg = [(1 - rs[a:b].mean() / rk[a:b].mean()) * 100 for a, b in ((0, 3), (3, 6), (6, 9), (9, 12))]
    print(f"\nSKF gain over KF: position {gg[0]:.0f}%  velocity {gg[1]:.0f}%  angles {gg[2]:.0f}%  rates {gg[3]:.0f}%"
          f"   ->  OVERALL {np.mean(gg):.0f}%   (try --aggr 5 for the 80-90% regime)")
    print(f"\nSKF mode accuracy: {acc * 100:.1f}%")
    if len(SWITCH) <= 6:
        for s, d in zip(SWITCH, dl):
            print(f"  switch at {s * dt:>4.1f} s -> detection delay: {'never' if d is None else f'{d} steps ({d * dt:.1f} s)'}")
    else:
        ok = [d for d in dl if d is not None]
        print(f"  {len(SWITCH)} switches, detected {len(ok)}, mean delay {np.mean(ok) if ok else float('nan'):.1f} steps")
    return pred


def save_values(X, Z, Ekf, Esk, PR, fname="values_all.csv"):
    """Every value, every step: true state, ordinary-KF estimate, SKF estimate, mode probabilities."""
    hdr = (["t", "true_mode", "skf_mode"] + [f"true_{n}" for n in NAMES] + [f"kf_{n}" for n in NAMES]
           + [f"skf_{n}" for n in NAMES] + [f"P_{m}" for m in MODES])
    rows = []
    for t in range(N + 1):
        tm = MODES[SEQ[t - 1]] if t else "-"
        rows.append([f"{t * dt:.1f}", tm, MODES[PR[t].argmax()]]
                    + [f"{v:.5f}" for v in np.concatenate([X[t], Ekf[t], Esk[t], PR[t]])])
    np.savetxt(fname, np.array([hdr] + rows, dtype=str), fmt="%s", delimiter=",")
    print(f"Saved all values (true / KF / SKF, every step) -> {fname}")


def snapshot(X, Ekf, Esk, PR, every=20):
    print(f"\nValues every {every * dt:.0f} s  (true | KF | SKF)")
    for i, n in enumerate(NAMES):
        print(f"  {n:<6}" + "  ".join(f"{X[t, i]:7.2f}|{Ekf[t, i]:7.2f}|{Esk[t, i]:7.2f}" for t in range(0, N + 1, every)))
    print("  t(s)  " + "  ".join(f"{t * dt:^23.1f}" for t in range(0, N + 1, every)))


def enhance(seed, qs, rmult, nseeds=6):
    """Which scenario widens the KF-vs-SKF gap? (averaged over seeds)"""
    sc = [("Baseline (spec)", 1, 1), ("Faster switching 2x", 2, 1), ("Faster switching 4x", 4, 1),
          ("Aggressive manoeuvres 2x", 1, 2), ("Aggressive manoeuvres 3x", 1, 3), ("Aggressive manoeuvres 5x", 1, 5), ("Aggressive manoeuvres 8x", 1, 8), ("Aggressive 3x + faster 2x", 2, 3)]
    print(f"\n{'Scenario':<28}{'posKF':>7}{'posSKF':>8}{'gain':>6}{'velKF':>7}{'velSKF':>8}{'gain':>6}{'acc%':>6}")
    for name, sp, ag in sc:
        set_scenario(sp, ag)
        r = np.zeros(5)
        for k in range(nseeds):
            X, Z, Ek, Es, PR = run_all(seed + k, rmult, qs)
            a, b = rmse(Ek, X), rmse(Es, X)
            r += np.array([a[:3].mean(), b[:3].mean(), a[3:6].mean(), b[3:6].mean(), mode_metrics(PR)[1]]) / nseeds
        print(f"{name:<28}{r[0]:>7.3f}{r[1]:>8.3f}{(1 - r[1] / r[0]) * 100:>5.0f}%{r[2]:>7.3f}{r[3]:>8.3f}{(1 - r[3] / r[2]) * 100:>5.0f}%{r[4] * 100:>6.1f}")
    set_scenario(args.speed, args.aggr, parse_seq(args.seq))


def sweep(seed, qs, mults=(1, 2, 4, 8, 10), nseeds=4):
    print(f"\nSensor sweep (avg over {nseeds} seeds)")
    print(f"{'R':>5} {'posKF':>7} {'posSKF':>7} {'velKF':>7} {'velSKF':>7} {'angKF':>7} {'angSKF':>7} {'acc%':>6} {'delay':>6}")
    for r in mults:
        agg, dls = np.zeros(7), []
        for s in range(nseeds):
            X, Z, Ek, Es, PR = run_all(seed + s, r, qs)
            a, b = rmse(Ek, X), rmse(Es, X)
            _, acc, dl = mode_metrics(PR)
            agg += np.array([a[:3].mean(), b[:3].mean(), a[3:6].mean(), b[3:6].mean(),
                             a[6:9].mean(), b[6:9].mean(), acc * 100]) / nseeds
            dls += [d for d in dl if d is not None]
        md = f"{np.mean(dls):.1f}" if dls else "-"
        print(f"{r:>4}x " + " ".join(f"{v:>7.3f}" for v in agg[:6]) + f" {agg[6]:>6.1f} {md:>6}")


if __name__ == "__main__":
    qs = [args.qh, args.qf, args.qt, args.qc]
    set_scenario(args.speed, args.aggr, parse_seq(args.seq))
    X, Z, Ekf, Esk, PR = run_all(args.seed, args.rmult, qs)
    PR_f, PR = PR, smooth_modes(PR, args.lag)
    pred = report(X, Ekf, Esk, PR)
    af = mode_metrics(PR_f)[1] * 100
    print(f"Mode accuracy (lag {args.lag}): {mode_metrics(PR)[1] * 100:.1f}%  | inaccuracy {100 - mode_metrics(PR)[1] * 100:.1f}%"
          f"  | pure filter (lag 0): {af:.1f}%   [max-accuracy run: --aggr 8 --lag 6]")
    snapshot(X, Ekf, Esk, PR)
    save_values(X, Z, Ekf, Esk, PR)
    make_plots(X, Z, Ekf, Esk, PR, pred, f"R x{args.rmult}, Qscale={qs}")
    print("\nSaved: A_position.png, B_hidden.png, B2_rates.png, C_modes.png")
    if args.enhance:
        enhance(args.seed, qs, args.rmult)
    if args.sweep:
        sweep(args.seed, qs)
    if args.animate:
        anim = animate(X, Z, Ekf, Esk, PR)
    elif args.show:
        plt.show()
