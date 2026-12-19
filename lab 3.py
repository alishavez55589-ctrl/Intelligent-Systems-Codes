"""HMM Localization (Lab 3) - GUI: Task 1 (filtering error) + Task 2 (Viterbi path accuracy)
Run:      python hmm_localization.py
Install:  pip install numpy matplotlib      (Linux: sudo apt install python3-tk)

Model (sir ke notes):
  * 4x16 grid, 64 - 22 obstacles = 42 states; sirf (row,col) matter karta hai
  * sensor e = 4 bits [E N W S] (obstacle = 1, free = 0), noise i.i.d. eps per bit
    P(e | x) = eps^d (1-eps)^(4-d)   -> har state ke liye 16x1 table, O_e = diagonal matrix
  * motion: P(x_t=j | x_t-1=i) = 1/n(i) (random, static nahi), T = 42x42
  * INITIAL: pehli observation NSW (bits E=0,N=1,W=1,S=1) thi => agent in 4 states me se kisi ek me,
    har ek ki probability 1/4:  (0,0), (0,11), (3,0), (3,7)
  * filter: f_1:t = alpha * O_e * T^T * f_1:t-1
Task 1: robot T steps chalta hai, har t par f_1:t se ek (sirf ek) sample = estimate, actual se Manhattan
        error. Ek trial = ek curve. N (=400) trials = N curves -> unka average = final graph.
Task 2: Viterbi (most likely path) vs actual path: jahan same 1, jahan alag 0; path accuracy = sum/len %.
"""
import tkinter as tk
from tkinter import ttk
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.collections import LineCollection
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Rectangle, Circle

# ------------------------------------------------------------ model
MAZE = ["0000100000100010",
        "1100101101010111",
        "1000101100000110",
        "0010001000010000"]               # 1 = obstacle, 0 = free
H, W = len(MAZE), len(MAZE[0])
DIRS = [(0, 1), (-1, 0), (0, -1), (1, 0)]  # bit k <-> E, N, W, S (global frame)
NM = "ENWS"
SYM = ["(1-ε)⁴", "ε(1-ε)³", "ε²(1-ε)²", "ε³(1-ε)", "ε⁴"]   # P(e|x) by mismatched bits d


def blocked(r, c):
    return r < 0 or r >= H or c < 0 or c >= W or MAZE[r][c] == "1"


CELLS = [(r, c) for r in range(H) for c in range(W) if not blocked(r, c)]
S = len(CELLS)
IDX = {rc: i for i, rc in enumerate(CELLS)}
ROW = np.array([r for r, _ in CELLS]); COL = np.array([c for _, c in CELLS])
TMASK = np.array([sum(1 << k for k, (dr, dc) in enumerate(DIRS) if blocked(r + dr, c + dc))
                  for r, c in CELLS])     # true sensor bits of every state
PC = np.array([0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4])  # popcount
NNB = np.zeros(S, int)
TM = np.zeros((S, S))                     # T[i, j] = P(x_t = j | x_t-1 = i)
for i, (r, c) in enumerate(CELLS):
    ns = [IDX[(r + dr, c + dc)] for dr, dc in DIRS if not blocked(r + dr, c + dc)]
    NNB[i] = len(ns)
    for j in ns:
        TM[i, j] = 1 / len(ns)
    if not ns:
        TM[i, i] = 1.0                    # isolated cell: robot stay karta hai
LOGT = np.full((S, S), -np.inf); LOGT[TM > 0] = np.log(TM[TM > 0])
TCDF = TM.cumsum(1)
INIT = [i for i in range(S) if TMASK[i] == 0b1110]   # E=0, N=1, W=1, S=1 (NSW)
F0 = np.zeros(S); F0[INIT] = 1 / len(INIT)
assert S == 42 and np.allclose(TM.sum(1), 1) and len(INIT) == 4


def manh(a, b):
    return np.abs(ROW[a] - ROW[b]) + np.abs(COL[a] - COL[b])


def sensor_table(eps):
    """O[e, x] = P(e | x): har state (column) ke liye 16x1 table."""
    lk = np.array([eps ** d * (1 - eps) ** (4 - d) for d in range(5)])
    return lk, lk[PC[np.arange(16)[:, None] ^ TMASK[None, :]]]


def prior_of(name):
    """Initial prior: 'four' = NSW wale 4 states (1/4 each), 'uniform' = saari 42 states (1/42)."""
    return (np.full(S, 1 / S), list(range(S))) if name == "uniform" else (F0, INIT)


def sample_rows(P, rng):
    """Har row (probability distribution) se ek sample."""
    u = rng.random(P.shape[0])[:, None]
    return np.minimum((u > P.cumsum(1)).sum(1), P.shape[1] - 1)


def simulate(eps, T, N, prior="four", rng=None):
    """N independent trials (vectorised). Har trial: actual path, e_t, filter, ek sample estimate, Viterbi."""
    rng = rng or np.random.default_rng()
    P = T + 1
    f0, init = prior_of(prior)
    lk, O = sensor_table(eps)
    act = np.zeros((N, P), int); est = np.zeros((N, P), int); E = np.zeros((N, P), int)
    ER = np.zeros((N, P), int); VIT = np.zeros((N, P), int); F = np.zeros((N, P, S), np.float32)
    x = rng.choice(init, size=N)                          # actual start: 4 states me se, prob 1/4
    B = np.tile(f0, (N, 1)); act[:, 0] = x; F[:, 0] = f0
    est[:, 0] = sample_rows(B, rng); ER[:, 0] = manh(est[:, 0], x)
    for t in range(1, P):
        x = np.minimum((rng.random(N)[:, None] > TCDF[x]).sum(1), S - 1)    # actual random motion
        act[:, t] = x
        E[:, t] = sample_rows(O[:, x].T, rng)             # e ~ P(e|x): 16x1 table of true state
        B = (B @ TM) * O[E[:, t]]                          # O_e . T^T . f
        B /= B.sum(1, keepdims=True)
        F[:, t] = B
        est[:, t] = sample_rows(B, rng)                    # SIRF EK sample = estimate
        ER[:, t] = manh(est[:, t], x)                      # Manhattan localization error
    # ---- Viterbi (most likely path x_0..x_T), log domain
    with np.errstate(divide="ignore"):
        delta = np.tile(np.log(f0), (N, 1)); logO = np.log(O)
    psi = np.zeros((N, P, S), np.uint8); last = np.zeros((N, P), int); last[:, 0] = delta.argmax(1)
    for t in range(1, P):
        cand = delta[:, :, None] + LOGT[None]              # (N, from i, to j)
        psi[:, t] = cand.argmax(1)
        delta = cand.max(1) + logO[E[:, t]]
        last[:, t] = delta.argmax(1)
    VIT[:, T] = delta.argmax(1)
    ar = np.arange(N)
    for t in range(T, 0, -1):
        VIT[:, t - 1] = psi[ar, t, VIT[:, t]]
    acc_len = np.full(P, np.nan)       # Viterbi sirf pehli L observations par, fraction of correct states
    acc_n = np.full((N, P), np.nan)    # har trial ki curve: accuracy vs L
    for L in range(1, P):
        cur = last[:, L]; ok = (cur == act[:, L]).astype(float)
        for t in range(L, 0, -1):
            cur = psi[ar, t, cur]; ok += (cur == act[:, t - 1])
        acc_n[:, L] = ok / (L + 1); acc_len[L] = acc_n[:, L].mean()
    match = (VIT == act).astype(int)                       # 1 = same, 0 = differ
    curves = ER[:, 1:]
    return dict(eps=eps, prior=prior, acc_len=acc_len, acc_n=acc_n, T=T, N=N, P=P, act=act, est=est, E=E, ER=ER, VIT=VIT, F=F, O=O, lk=lk,
                match=match, curves=curves, avg=curves.mean(0),
                acc_trial=match.mean(1) * 100, acc_t=match.mean(0) * 100)


# ------------------------------------------------------------ helpers
def fs(i):
    return f"#{i + 1} (r{CELLS[i][0]},c{CELLS[i][1]})"


def bs(m):
    return " ".join(str((m >> k) & 1) for k in range(4))


def neigh_text(x):
    r, c = CELLS[x]; out = []
    for k, (dr, dc) in enumerate(DIRS):
        rr, cc = r + dr, c + dc
        kind = "wall" if not (0 <= rr < H and 0 <= cc < W) else ("obstacle" if MAZE[rr][cc] == "1" else "free")
        out.append(f"{NM[k]}:{kind}={0 if kind == 'free' else 1}")
    return "  ".join(out)


def pfmt(v):
    return "0" if v < 1e-9 else ("<.001" if v < .0005 else f"{v:.3f}")


def draw_grid(ax, val=None, raw=False, truth=None, est=None, paths=None):
    ax.clear(); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_aspect("equal"); ax.axis("off")
    mx = float(val.max()) if val is not None and val.max() > 0 else 1
    for r in range(H):
        for c in range(W):
            if MAZE[r][c] == "1":
                ax.add_patch(Rectangle((c, r), 1, 1, fc="#555555", ec="#999999", lw=.6)); continue
            i = IDX[(r, c)]
            ax.add_patch(Rectangle((c, r), 1, 1, fc="white", ec="#999999", lw=.6))
            if val is not None:                              # HAR state par uski probability
                ax.add_patch(Rectangle((c, r), 1, 1, fc="#4363d8", ec="none", alpha=float(val[i] / mx * .7)))
                ax.text(c + .5, r + .66, pfmt(val[i]), ha="center", va="center", fontsize=7)
            ax.text(c + .05, r + .05, str(i + 1), fontsize=6, color="#666666", va="top")
    if paths is not None:                                     # (actual path, viterbi path)
        for arr, col, dy, ls in ((paths[0], "#e6194b", -.12, "-"), (paths[1], "#4363d8", .12, "--")):
            xs = [CELLS[i][1] + .5 for i in arr]; ys = [CELLS[i][0] + .5 + dy for i in arr]
            ax.plot(xs, ys, ls, color=col, lw=1.8, marker="o", ms=3)
            ax.plot(xs[0], ys[0], "s", color=col, ms=8); ax.plot(xs[-1], ys[-1], "*", color=col, ms=12)
        ax.set_xlim(0, W); ax.set_ylim(H, 0)
    if est is not None:
        r, c = CELLS[est]
        ax.add_patch(Circle((c + .5, r + .45), .34, fill=False, ec="#2ca02c", lw=2.5))
    if truth is not None:
        r, c = CELLS[truth]
        ax.add_patch(Circle((c + .5, r + .45), .2, fc="#e6194b", ec="none"))
        ax.text(c + .5, r + .45, "X", color="white", ha="center", va="center", fontsize=8, fontweight="bold")


def make_fig(parent, w, h):
    fig = Figure(figsize=(w, h), dpi=80)
    cv = FigureCanvasTkAgg(fig, parent); cv.get_tk_widget().pack(fill="x")
    return fig, cv


def make_tree(parent, cols, widths, height=8):
    fr = ttk.Frame(parent)
    tree = ttk.Treeview(fr, columns=cols, show="headings", height=height)
    for c, w in zip(cols, widths):
        tree.heading(c, text=c); tree.column(c, width=w, anchor="w")
    sb = ttk.Scrollbar(fr, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=sb.set)
    tree.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y")
    return fr, tree


# ------------------------------------------------------------ GUI
SLOW = 2        # live mode: pehli 2 curves step-by-step dikhti hain


class App:
    def __init__(s, root):
        s.root = root; s.res = None; s.n = 0; s.t = 1; s.n2 = 0
        s.lock = False; s.shown_t = None; s.shown_n2 = None; s.job = None; s.ljob = None; s.live = None; s.shown_n = None
        root.title("HMM Localization (Lab 3)"); root.geometry("1380x880")
        s.build_top()
        nb = ttk.Notebook(root); nb.pack(fill="both", expand=True, padx=4, pady=2)
        p1, p2 = ttk.Frame(nb), ttk.Frame(nb)
        nb.add(p1, text="  Task 1: Filtering + localization error  ")
        nb.add(p2, text="  Task 2: Viterbi path accuracy  ")
        p3 = ttk.Frame(nb); nb.add(p3, text="  Figure 15.8: ε comparison  ")
        s.cmp = {}; s.cmp_sig = None
        s.build_t1(p1); s.build_t2(p2); s.build_t3(p3)
        s.show_initial()

    # ---------------- compact parameter bar
    def build_top(s):
        top = ttk.LabelFrame(s.root, text="Parameters"); top.pack(fill="x", padx=6, pady=2)
        s.v_eps = tk.DoubleVar(value=0.2); s.v_T = tk.IntVar(value=42); s.v_N = tk.IntVar(value=400)
        s.v_spd = tk.IntVar(value=4); s.v_live = tk.BooleanVar(value=True)
        for c, (txt, var, lo, hi, res) in enumerate([
                ("ε  (i.i.d. sensor noise)", s.v_eps, 0.0, 0.4, 0.01), ("T  (steps)", s.v_T, 4, 200, 1),
                ("Trials (curves)", s.v_N, 50, 1000, 50), ("Live speed (trials/frame)", s.v_spd, 1, 50, 1)]):
            ttk.Label(top, text=txt, font=("TkDefaultFont", 8)).grid(row=0, column=c, sticky="w", padx=8)
            tk.Scale(top, from_=lo, to=hi, resolution=res, orient="horizontal", variable=var, length=150,
                     sliderlength=14, width=9, font=("TkDefaultFont", 8)).grid(row=1, column=c, padx=8)
        ttk.Label(top, text="Initial prior", font=("TkDefaultFont", 8)).grid(row=0, column=4, sticky="w", padx=8)
        s.v_prior = tk.StringVar(value="4 states (NSW) 1/4 each")
        pcb = ttk.Combobox(top, textvariable=s.v_prior, state="readonly", width=22,
                           values=["4 states (NSW) 1/4 each", "uniform 1/42 (textbook)"])
        pcb.grid(row=1, column=4, padx=8); pcb.bind("<<ComboboxSelected>>", lambda e: s.on_prior())
        bf = ttk.Frame(top); bf.grid(row=0, column=5, rowspan=2, padx=12)
        ttk.Button(bf, text="Run", command=s.run).pack(side="left", padx=3)
        ttk.Checkbutton(bf, text="Live", variable=s.v_live).pack(side="left", padx=3)
        ttk.Button(bf, text="Stop", command=s.stop_all).pack(side="left", padx=3)

    # ---------------- Task 1 tab
    def build_t1(s, p):
        L = ttk.Frame(p); L.pack(side="left", fill="y", padx=4, pady=4)
        R = ttk.Frame(p); R.pack(side="left", fill="both", expand=True, padx=4, pady=4)
        s.init_lbl = tk.Label(L, text="", justify="left", anchor="w", wraplength=620, bg="#fff4cc", padx=6, pady=3)
        s.init_lbl.pack(fill="x")
        f = ttk.LabelFrame(L, text="Grid: har state par uski probability | red X = actual X_t | green ring = estimate (sirf 1 sample)")
        f.pack(fill="x", pady=3)
        bar = ttk.Frame(f); bar.pack(fill="x")
        ttk.Label(bar, text=" Trial #").pack(side="left")
        s.v_n = tk.IntVar(value=1)
        s.spin1 = tk.Spinbox(bar, from_=1, to=400, width=5, textvariable=s.v_n, command=s.on_spin1)
        s.spin1.pack(side="left"); s.spin1.bind("<Return>", lambda e: s.on_spin1())
        ttk.Label(bar, text="  t").pack(side="left")
        s.tsc = tk.Scale(bar, from_=0, to=42, orient="horizontal", length=260, sliderlength=14, width=9, command=s.on_tscale)
        s.tsc.pack(side="left", padx=4)
        ttk.Button(bar, text="<", width=3, command=lambda: s.step_t(-1)).pack(side="left")
        ttk.Button(bar, text=">", width=3, command=lambda: s.step_t(1)).pack(side="left")
        s.bplay = ttk.Button(bar, text="Play", width=7, command=s.play); s.bplay.pack(side="left", padx=4)
        vb = ttk.Frame(f); vb.pack(fill="x")
        ttk.Label(vb, text=" Grid:").pack(side="left")
        s.vw = tk.IntVar(value=3)
        for k, txt in enumerate(["f(t-1)", "T^T f(t-1) motion", "diag(O_e) sensor", "f(t) normalized"]):
            ttk.Radiobutton(vb, text=txt, variable=s.vw, value=k, command=s.redraw_trace).pack(side="left", padx=3)
        s.fg1, s.cv1 = make_fig(f, 7.4, 1.75)
        s.ax1 = s.fg1.add_axes([0, 0, 1, 1])
        s.info = tk.Label(L, text="Run dabayein.", justify="left", anchor="w", wraplength=620, bg="#eeeeee", padx=6, pady=3)
        s.info.pack(fill="x", pady=3)
        fs_ = ttk.LabelFrame(L, text="Sensor model: P(e | X) ka 16x1 table (ε me)   [blue = sach me bits, pink = sampled e_t]")
        fs_.pack(fill="both", expand=True)
        tp = ttk.Frame(fs_); tp.pack(fill="x")
        ttk.Label(tp, text=" State:").pack(side="left")
        s.cb = ttk.Combobox(tp, values=["Actual X_t (auto)"] + [fs(i) for i in range(S)], state="readonly", width=20)
        s.cb.current(0); s.cb.pack(side="left", padx=4); s.cb.bind("<<ComboboxSelected>>", lambda e: s.refresh_sensor())
        s.sens_lbl = ttk.Label(tp, text=""); s.sens_lbl.pack(side="left", padx=4)
        ff, s.tsens = make_tree(fs_, ("e [E N W S]", "d", "P(e | X) in terms of ε", "value"), (110, 40, 190, 100), height=16)
        ff.pack(fill="both", expand=True)
        s.tsens.tag_configure("true", background="#cfd8ff"); s.tsens.tag_configure("se", background="#ffb3c1")
        # right
        f4 = ttk.LabelFrame(R, text="Average localization error vs t   (har trial ka ek curve; bold = sab ka average; click = point ki calculation)")
        f4.pack(fill="x")
        s.fg2 = Figure(figsize=(6.8, 3.5), dpi=80); s.ax2 = s.fg2.add_subplot(111)
        s.fg2.subplots_adjust(left=.09, right=.98, top=.9, bottom=.16)
        s.cv2 = FigureCanvasTkAgg(s.fg2, f4); s.cv2.get_tk_widget().pack(fill="x")
        s.cv2.mpl_connect("button_press_event", s.on_chart)
        s.summary = tk.Label(R, text="", justify="left", anchor="w", wraplength=640, bg="#eeeeee", padx=6, pady=3)
        s.summary.pack(fill="x", pady=3)
        nb = ttk.Notebook(R); nb.pack(fill="both", expand=True)
        fa, s.tree = make_tree(nb, ("Trial #", "Actual X_t", "Estimate (1 sample)", "Manhattan error"), (60, 170, 170, 120))
        fb, s.tall = make_tree(nb, ("t", "Sum of errors", "Average"), (60, 130, 120))
        fc, s.tst = make_tree(nb, ("State", "(row,col)", "True bits [E N W S]", "n(i) neighbours"), (70, 90, 150, 130))
        for i, (r, c) in enumerate(CELLS):
            s.tst.insert("", "end", values=(f"#{i + 1}", f"({r},{c})", bs(TMASK[i]), NNB[i]))
        fd = ttk.Frame(nb)
        fgT = Figure(figsize=(5.2, 3.2), dpi=80); axT = fgT.add_subplot(111)
        im = axT.imshow(TM, cmap="Blues"); fgT.colorbar(im, ax=axT)
        axT.set_title("T (42x42): row i = from, column j = to", fontsize=9); fgT.tight_layout()
        FigureCanvasTkAgg(fgT, fd).get_tk_widget().pack(fill="both", expand=True)
        fe_, s.tcur = make_tree(nb, ("t", "Actual X_t", "Estimate (1 sample)", "Manhattan error"), (50, 170, 170, 120))
        nb.add(fe_, text="Curve of selected trial"); nb.add(fa, text="Trials at selected t"); nb.add(fb, text="All points"); nb.add(fc, text="42 states"); nb.add(fd, text="T matrix")
        s.v_eps.trace_add("write", lambda *a: s.res is None and s.refresh_sensor())

    # ---------------- Figure 15.8 tab: ε comparison
    def build_t3(s, p):
        bar = ttk.Frame(p); bar.pack(fill="x", pady=3, padx=4)
        ttk.Button(bar, text="Standard set chalao (ε = 0.20, 0.10, 0.05, 0.02, 0.00)", command=s.cmp_standard).pack(side="left", padx=3)
        ttk.Button(bar, text="Clear", command=s.cmp_clear).pack(side="left", padx=3)
        ttk.Button(bar, text="Save PNG", command=s.cmp_save).pack(side="left", padx=3)
        s.cmp_lbl = ttk.Label(bar, text="Har Run apni ε ka curve yahan jod deta hai (ε slider badal kar Run karte jayein). "
                                        "Same T / Trials / prior chahiye, warna purane curves clear ho jate hain.")
        s.cmp_lbl.pack(side="left", padx=8)
        s.fg5 = Figure(figsize=(12, 4.8), dpi=80)
        s.cv5 = FigureCanvasTkAgg(s.fg5, p); s.cv5.get_tk_widget().pack(fill="both", expand=True)
        s.draw_cmp()

    def cmp_add(s, r):
        sig = (r["T"], r["N"], r["prior"])
        if sig != s.cmp_sig: s.cmp.clear(); s.cmp_sig = sig
        s.cmp[round(r["eps"], 3)] = (r["avg"], r["acc_len"][1:])
        s.draw_cmp()

    def cmp_standard(s):
        s.stop_all(); T, N, pr = int(s.v_T.get()), int(s.v_N.get()), s.prior_name()
        for e in (0.2, 0.1, 0.05, 0.02, 0.0):
            s.cmp_lbl.config(text=f"chal raha hai: ε = {e:.2f} ...  ({N} runs, T = {T})"); s.root.update_idletasks()
            s.cmp_add(simulate(e, T, N, pr))
        s.cmp_lbl.config(text=f"Done: {N} runs per ε, T = {T}.")

    def cmp_clear(s):
        s.cmp.clear(); s.cmp_sig = None; s.draw_cmp()

    def cmp_save(s):
        s.fg5.savefig("figure_15_8.png", dpi=150); s.cmp_lbl.config(text="Saved: figure_15_8.png (current folder)")

    def draw_cmp(s):
        s.fg5.clear(); a = s.fg5.add_subplot(121); b = s.fg5.add_subplot(122)
        sty = {0.2: "-", 0.1: "--", 0.05: ":", 0.02: (0, (1, 1.5)), 0.0: "-."}
        extra = iter(["#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#17becf"])

        def style(e):
            return ("k", sty[e]) if e in sty else (next(extra), "-")
        T = s.cmp_sig[0] if s.cmp_sig else int(s.v_T.get())
        for ax, idx, rev, ylab, cap in ((a, 0, True, "Localization error", "(a)"), (b, 1, False, "Path accuracy", "(b)")):
            extra = iter(["#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#17becf"])
            for e in sorted(s.cmp, reverse=rev):
                c, ls = style(e); y = s.cmp[e][idx]
                ax.plot(range(1, len(y) + 1), y, color=c, ls=ls, lw=1.4, label=f"ε = {e:.2f}")
            ax.set_xlim(0, T + 1); ax.set_xlabel(f"Number of observations\n{cap}"); ax.set_ylabel(ylab)
            if idx == 1: ax.set_ylim(0, 1.02)
            else: ax.set_ylim(bottom=0)
            ax.grid(alpha=.25)
            if s.cmp: ax.legend(loc="upper right" if idx == 0 else "lower right", frameon=False, fontsize=9)
        s.fg5.suptitle("Performance of HMM localization vs length of observation sequence (single-sample estimate; Viterbi accuracy on first L observations)",
                       fontsize=9)
        s.fg5.tight_layout(); s.cv5.draw_idle()

    # ---------------- Task 2 tab
    def build_t2(s, p):
        L = ttk.Frame(p); L.pack(side="left", fill="y", padx=4, pady=4)
        R = ttk.Frame(p); R.pack(side="left", fill="both", expand=True, padx=4, pady=4)
        tk.Label(L, justify="left", anchor="w", wraplength=640, bg="#fff4cc", padx=6, pady=3,
                 text=("Viterbi = e_1..e_T dekh kar sab se likely poora path (x_0..x_T).  Actual path se compare: "
                       "jahan state same = 1, jahan alag = 0.  Path accuracy = (sum of matches) / (path length) x 100 %.")).pack(fill="x")
        f = ttk.LabelFrame(L, text="Paths:  red solid = actual path,  blue dashed = Viterbi path  (square = start, star = end)")
        f.pack(fill="x", pady=3)
        bar = ttk.Frame(f); bar.pack(fill="x")
        ttk.Label(bar, text=" Trial #").pack(side="left")
        s.v_n2 = tk.IntVar(value=1)
        s.spin2 = tk.Spinbox(bar, from_=1, to=400, width=5, textvariable=s.v_n2, command=s.on_spin2)
        s.spin2.pack(side="left"); s.spin2.bind("<Return>", lambda e: s.on_spin2())
        ttk.Label(bar, text="   path up to t").pack(side="left")
        s.tsc2 = tk.Scale(bar, from_=0, to=42, orient="horizontal", length=260, sliderlength=14, width=9, command=lambda v: s.draw_t2())
        s.tsc2.pack(side="left", padx=4)
        s.fg3, s.cv3 = make_fig(f, 7.4, 2.3)
        s.ax3 = s.fg3.add_axes([0, 0, 1, 1])
        s.info2 = tk.Label(L, text="Run dabayein.", justify="left", anchor="w", wraplength=640, bg="#eeeeee", padx=6, pady=3)
        s.info2.pack(fill="x", pady=3)
        s.matchlbl = tk.Label(L, text="", justify="left", anchor="w", wraplength=640, font=("Courier", 9))
        s.matchlbl.pack(fill="x")
        fm, s.tm2 = make_tree(L, ("t", "Actual X_t", "Viterbi X_t", "Match (1 same / 0 differ)"), (50, 170, 170, 170), height=14)
        fm.pack(fill="both", expand=True)
        s.tm2.tag_configure("bad", background="#ffd0d0")
        f5 = ttk.LabelFrame(R, text="Path accuracy vs number of observations L (Viterbi sirf pehli L observations par; 400 curves + average)  |  har trial ki accuracy ka histogram")
        f5.pack(fill="x")
        s.fg4 = Figure(figsize=(6.8, 3.5), dpi=80)
        s.cv4 = FigureCanvasTkAgg(s.fg4, f5); s.cv4.get_tk_widget().pack(fill="x")
        s.summary2 = tk.Label(R, text="", justify="left", anchor="w", wraplength=640, bg="#eeeeee", padx=6, pady=3)
        s.summary2.pack(fill="x", pady=3)

    # ---------------- initial state display (pehle)
    def prior_name(s):
        return "uniform" if s.v_prior.get().startswith("uniform") else "four"

    def update_init_label(s):
        if s.prior_name() == "four":
            names = ",  ".join(fs(i) for i in INIT)
            s.init_lbl.config(text=(f"INITIAL STATE: agent in 4 states me se kisi ek me hai (jahan pehli observation NSW: bits [E N W S] = 0 1 1 1):\n"
                                    f"{names}\nHar ek ki probability = 1/4 = 0.25, baaki states ki 0.  (Actual start inhi 4 me se random chuna jata hai.)"))
        else:
            s.init_lbl.config(text=f"INITIAL STATE: agent kisi bhi state me ho sakta hai, har ek ki probability 1/{S} = {1 / S:.3f}.")

    def on_prior(s):
        s.update_init_label()
        if not s.res: draw_grid(s.ax1, prior_of(s.prior_name())[0], False, None, None); s.cv1.draw_idle()

    def show_initial(s):
        s.update_init_label()
        draw_grid(s.ax1, prior_of(s.prior_name())[0], False, None, None); s.cv1.draw()
        draw_grid(s.ax3, None); s.cv3.draw()
        s.refresh_sensor()

    # ---------------- sensor table
    def refresh_sensor(s):
        r = s.res
        eps = r["eps"] if r else float(s.v_eps.get())
        k_ = s.cb.current(); e_s = None
        if k_ <= 0:
            i = int(r["act"][s.n, s.t]) if r else INIT[0]
            if r and s.t > 0: e_s = int(r["E"][s.n, s.t])
        else:
            i = k_ - 1
        s.tsens.delete(*s.tsens.get_children())
        for k in range(16):
            d = int(PC[k ^ TMASK[i]]); tags = []
            if d == 0: tags.append("true")
            if e_s is not None and k == e_s: tags.append("se")
            s.tsens.insert("", "end", tags=tuple(tags),
                           values=(bs(k), d, SYM[d], f"{eps ** d * (1 - eps) ** (4 - d):.5f}"))
        s.sens_lbl.config(text=f"{fs(i)}  true bits = {bs(TMASK[i])}   ε = {eps:.2f}  (sum of 16 = 1)")

    # ---------------- run
    def run(s):
        s.stop_all()
        s.update_init_label()
        r = s.res = simulate(float(s.v_eps.get()), int(s.v_T.get()), int(s.v_N.get()), s.prior_name())
        s.cmp_add(r)
        for sp in (s.spin1, s.spin2): sp.config(to=r["N"])
        for sc in (s.tsc, s.tsc2): sc.config(to=r["T"])
        s.tall.delete(*s.tall.get_children())
        for t in range(1, r["T"] + 1):
            s.tall.insert("", "end", values=(t, int(r["curves"][:, t - 1].sum()), f"{r['avg'][t - 1]:.3f}"))
        s.n, s.n2, s.shown_t, s.shown_n2, s.shown_n = 0, 0, None, None, None
        s.v_n.set(1); s.v_n2.set(1)
        s.draw_chart2(); s.draw_t2()
        if s.v_live.get(): s.live = dict(k=0, t=0); s.live_frame()
        else: s.set_sel(0, 1)

    def set_sel(s, n, t):
        s.n, s.t = n, t; s.lock = True; s.tsc.set(t); s.v_n.set(n + 1); s.lock = False
        s.draw_trace(); s.draw_chart(); s.show_detail()

    def on_spin1(s):
        if s.res and not s.live:
            try: s.set_sel(min(s.res["N"], max(1, int(s.v_n.get()))) - 1, s.t)
            except tk.TclError: pass

    def on_spin2(s):
        if s.res:
            try: s.n2 = min(s.res["N"], max(1, int(s.v_n2.get()))) - 1; s.draw_t2()
            except tk.TclError: pass

    def on_tscale(s, v):
        if s.res and not s.lock and not s.live: s.set_sel(s.n, int(float(v)))

    def step_t(s, d):
        if s.res and not s.live: s.set_sel(s.n, min(s.res["T"], max(0, s.t + d)))

    def redraw_trace(s):
        if s.res and not s.live: s.draw_trace()

    def play(s):
        if not s.res or s.live: return
        if s.job: s.stop_play(); return
        if s.t >= s.res["T"]: s.set_sel(s.n, 0)
        s.bplay.config(text="Pause"); s.tick()

    def tick(s):
        if s.t >= s.res["T"]: s.stop_play(); return
        s.set_sel(s.n, s.t + 1); s.job = s.root.after(450, s.tick)

    def stop_play(s):
        if s.job: s.root.after_cancel(s.job)
        s.job = None; s.bplay.config(text="Play")

    def stop_all(s):
        s.stop_play()
        if s.ljob: s.root.after_cancel(s.ljob)
        was = s.live; s.ljob = None; s.live = None
        if was and s.res: s.set_sel(0, 1)

    def on_chart(s, ev):
        if s.res and not s.live and ev.inaxes is s.ax2 and ev.xdata is not None:
            s.set_sel(s.n, int(min(s.res["T"], max(1, round(ev.xdata)))))

    # ---------------- live: trials (curves) ek ek karke
    def live_frame(s):
        L = s.live
        if not L: return
        r = s.res; N = r["N"]; T = r["T"]
        if L["k"] < min(SLOW, N):                              # pehli SLOW curves: step by step
            L["t"] += 1; k, t = L["k"], L["t"]; s.n, s.t = k, t
            s.draw_trace(); s.draw_chart(live_k=k, partial_t=t)
            s.summary.config(text=(f"LIVE curve {k + 1}: robot ne step {t}/{T} chala -> belief se 1 sample estimate -> "
                                   f"Manhattan error = {int(r['ER'][k, t])}.  (orange curve me ab {t} points hain)"))
            if t >= T: L["k"] += 1; L["t"] = 0
            s.ljob = s.root.after(70, s.live_frame); return
        L["k"] = min(N, L["k"] + int(s.v_spd.get())); k = L["k"]
        s.draw_chart(live_k=k)
        s.summary.config(text=(f"LIVE: {k}/{N} trials chal chuke  ->  {k} curves.  Bold line = in {k} curves ka average.\n"
                               f"Har trial: robot T={r['T']} steps chala, har t par 1 sample estimate, actual se Manhattan error."))
        if k >= N:
            s.live = None; s.ljob = None; s.set_sel(0, 1); return
        s.ljob = s.root.after(30, s.live_frame)

    # ---------------- Task 1 drawing
    def draw_trace(s):
        r = s.res; n, t = s.n, s.t; x = int(r["act"][n, t]); v = s.vw.get(); raw = False
        F = r["F"][n]
        if t == 0 or v == 0: val = F[max(0, t - 1)]
        elif v == 1: val = TM.T @ F[t - 1]
        elif v == 2: val = r["O"][r["E"][n, t]]; raw = True
        else: val = F[t]
        es = int(r["est"][n, t])
        draw_grid(s.ax1, val.astype(float), raw, x, es); s.cv1.draw_idle()
        txt = (f"Trial {n + 1}, t = {t}:  X_t (actual) = {fs(x)}   |   estimate (1 sample from f_t) = {fs(es)}"
               f"   |   Manhattan error = {int(r['ER'][n, t])}")
        if t == 0:
            txt += "\nStart: f0 = 1/4 on 4 initial states."
        else:
            e = int(r["E"][n, t]); fl = e ^ int(TMASK[x])
            fln = ",".join(NM[k] for k in range(4) if (fl >> k) & 1) or "koi flip nahi"
            txt += (f"\nPados: {neigh_text(x)}\nSach me bits {bs(int(TMASK[x]))}  ->  sampled e_{t}: {bs(e)}  "
                    f"(flipped: {fln}),  P(e_t|X_t) = {r['lk'][PC[fl]]:.4f}")
        s.info.config(text=txt); s.refresh_sensor()

    def draw_chart(s, live_k=None, partial_t=None):
        r = s.res; ax = s.ax2; ax.clear(); T = r["T"]; xs = np.arange(1, T + 1)
        k = r["N"] if live_k is None else live_k; cur = r["curves"][:k]
        if k:
            ax.add_collection(LineCollection([np.column_stack([xs, c]) for c in cur], colors="#4363d8", alpha=.10, linewidths=.8))
            avg = cur.mean(0)
            ax.plot(xs, avg, "-o", ms=3, lw=2.2, color="#d62728", label="average of curves")
        if partial_t:                                          # slow motion: curve ban rahi hai
            ax.plot(xs[:partial_t], r["curves"][k, :partial_t], "-o", ms=4, lw=2.4, color="#ff7f0e", label=f"curve {k + 1} (ban rahi hai)")
        if live_k is None:
            ax.plot(xs, r["curves"][s.n], "-", lw=2, color="#ff7f0e", label=f"trial {s.n + 1} ki apni curve")
            st = max(1, s.t)
            ax.axvline(st, ls="--", color="#555555"); ax.plot([st], [avg[st - 1]], "o", ms=9, color="#d62728")
        top = max(float(np.percentile(r["curves"], 98)) + 1, float(r["avg"].max()) * 1.3, 3)
        ax.set_xlim(0, T + 1); ax.set_ylim(0, top)
        ax.set_title(f"ε = {r['eps']:.2f},  T = {T},  {k} curves (har curve = ek robot run, 1 sample/step)" + ("  LIVE" if live_k is not None else ""), fontsize=10)
        ax.set_xlabel("time step t"); ax.set_ylabel("localization error (Manhattan, cells)")
        ax.grid(alpha=.3); ax.legend(loc="upper right", fontsize=8); s.cv2.draw_idle()

    def show_detail(s):
        r = s.res; t = max(1, s.t)
        if t != s.shown_t:
            s.shown_t = t; s.tree.delete(*s.tree.get_children())
            for n in range(r["N"]):
                s.tree.insert("", "end", values=(n + 1, fs(r["act"][n, t]), fs(r["est"][n, t]), int(r["ER"][n, t])))
        if s.n != s.shown_n:                                   # ek trial = ek curve (T points)
            s.shown_n = s.n; s.tcur.delete(*s.tcur.get_children())
            for tt in range(1, r["T"] + 1):
                s.tcur.insert("", "end", values=(tt, fs(r["act"][s.n, tt]), fs(r["est"][s.n, tt]), int(r["ER"][s.n, tt])))
        e = r["ER"][:, t]
        s.summary.config(text=(f"t = {t}:  Average localization error = (sum of error of {r['N']} trials) / {r['N']} = "
                               f"{int(e.sum())} / {r['N']} = {e.mean():.3f} cells\n"
                               f"Har trial: actual X_t vs usi t par 1 sample estimate, error = |d row| + |d col| (Manhattan)."))

    # ---------------- Task 2
    def draw_t2(s):
        r = s.res
        if not r: return
        n = s.n2; upto = min(int(s.tsc2.get()), r["T"])
        a, v = r["act"][n], r["VIT"][n]
        draw_grid(s.ax3, None, False, None, None, paths=(a[:upto + 1], v[:upto + 1])); s.cv3.draw_idle()
        m = r["match"][n]
        s.info2.config(text=(f"Trial {n + 1}:  actual path {fs(a[0])} -> {fs(a[r['T']])},   Viterbi path {fs(v[0])} -> {fs(v[r['T']])}\n"
                             f"sum of matches = {int(m.sum())} / {r['P']}   ->   PATH ACCURACY = {r['acc_trial'][n]:.1f} %"))
        s.matchlbl.config(text="match = " + " ".join(str(int(x)) for x in m))
        if s.shown_n2 != n:
            s.shown_n2 = n; s.tm2.delete(*s.tm2.get_children())
            for t in range(r["P"]):
                s.tm2.insert("", "end", tags=() if m[t] else ("bad",), values=(t, fs(a[t]), fs(v[t]), int(m[t])))

    def draw_chart2(s):
        r = s.res; s.fg4.clear()
        a1 = s.fg4.add_subplot(121); a2 = s.fg4.add_subplot(122)
        Ls = np.arange(1, r["P"])
        a1.add_collection(LineCollection([np.column_stack([Ls, c]) for c in r["acc_n"][:, 1:]], colors="#4363d8", alpha=.10, linewidths=.8))
        a1.plot(Ls, r["acc_len"][1:], "-o", ms=3, lw=2.2, color="#d62728", label="average of curves")
        a1.set_xlim(0, r["T"] + 1); a1.set_ylim(0, 1); a1.legend(loc="lower right", fontsize=8)
        a1.set_xlabel("Number of observations L"); a1.set_ylabel("Path accuracy (0 to 1)"); a1.grid(alpha=.3)
        a1.set_title("Viterbi path accuracy vs number of observations", fontsize=9)
        a2.hist(r["acc_trial"] / 100, bins=np.linspace(0, 1, 21), color="#4363d8", edgecolor="white")
        mean = r["acc_trial"].mean(); a2.axvline(mean / 100, color="#d62728", lw=2)
        a2.set_xlabel("path accuracy of a trial (0 to 1)"); a2.set_ylabel("number of trials"); a2.set_xlim(0, 1); a2.set_title(f"mean = {mean / 100:.3f}  ({mean:.1f} %)", fontsize=9)
        s.fg4.tight_layout(); s.cv4.draw_idle()
        s.summary2.config(text=(f"{r['N']} trials, T = {r['T']}, ε = {r['eps']:.2f}:  AVERAGE PATH ACCURACY = {mean:.1f} %   "
                                f"(min {r['acc_trial'].min():.1f} %, max {r['acc_trial'].max():.1f} %)"))


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
