#!/usr/bin/env python3
"""
LAB-8  |  MLP (ANN) LIVE STUDIO
================================
Run:   python3 Lab8_MLP_Live.py          (needs only numpy + matplotlib)

Everything is inside ONE matplotlib window - nothing is saved to disk.

PART 1  Whiteboard task : points BELOW L1 AND ABOVE L2 -> 'o' (class 0), ELSE 'x' (class 1).
PART 2  Quadcopter flight-mode recognition (12 state variables, STRAIGHT=0 / GENTLE TURN=1),
        manual "Part (c)": flight-level 35/7/8 split, scaling from TRAIN only, Adam + BCE,
        early stopping on validation loss, baselines (logistic regression, linear SVM).

LIVE CONTROLS (left panel)
  * Hidden layers textbox : "16,16"  = two layers of 16 perceptrons,  "32,16,8" = funnel,
                            "3x16" = three layers of 16,  empty / "none" = no hidden layer.
  * layers / neurons sliders, activation, lr, epochs, batch, weight decay, dropout, patience, seed.
  * Part-1 sliders move L1 / L2 and the label noise (data is re-labelled instantly).
  * Buttons: Train | Stop | Run sequence (0,1,2,3 hidden) | Evaluate TEST | Regenerate data | Reset session

HARD LIMITS (enforced): hidden layers 0-10, neurons per layer 1-512, epochs <= 2000, batch <= 4096.
"""
import os, re, time, warnings
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, TextBox, RadioButtons
from matplotlib.collections import LineCollection

warnings.filterwarnings("ignore")
plt.rcParams["keymap.save"] = []            # no saving: disable the 's' shortcut
plt.rcParams["font.size"] = 8

LIMITS = dict(layers=10, neurons=512, epochs=2000, batch=4096)
ACTS = ["relu", "leaky_relu", "tanh", "sigmoid", "linear"]
FEATS = ["x", "y", "z", "vx", "vy", "vz", "phi", "theta", "psi", "p", "q", "r"]

# ============================================================== MLP ENGINE (NumPy)
_sig = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))
ACT = {
    "relu":       (lambda z: np.maximum(0.0, z),           lambda z, a: (z > 0).astype(z.dtype)),
    "leaky_relu": (lambda z: np.where(z > 0, z, 0.01 * z), lambda z, a: np.where(z > 0, 1.0, 0.01)),
    "tanh":       (np.tanh,                                lambda z, a: 1.0 - a ** 2),
    "sigmoid":    (_sig,                                   lambda z, a: a * (1.0 - a)),
    "linear":     (lambda z: z,                            lambda z, a: np.ones_like(z)),
}

def bce_logits(z, y):
    return float(np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))))

class MLP:
    def __init__(self, hidden, act, in_dim, seed=0, dropout=0.0):
        self.hidden, self.act, self.p = list(hidden), act, dropout
        self.rng = np.random.default_rng(seed)
        dims = [in_dim] + self.hidden + [1]
        self.W, self.b = [], []
        for i in range(len(dims) - 1):
            he = act in ("relu", "leaky_relu") and i < len(dims) - 2
            self.W.append(self.rng.normal(0, np.sqrt((2.0 if he else 1.0) / dims[i]), (dims[i], dims[i + 1])))
            self.b.append(np.zeros(dims[i + 1]))

    @property
    def n_params(self):
        return int(sum(w.size + b.size for w, b in zip(self.W, self.b)))

    def forward(self, X, train=False):
        f = ACT[self.act][0]; L = len(self.W); a = X
        cache = [(None, None, X, None)]                      # (z, a_raw, a_used, dropout_mask)
        for i in range(L):
            z = a @ self.W[i] + self.b[i]
            if i < L - 1:
                a_raw = f(z); mask = None; a = a_raw
                if train and self.p > 0:
                    mask = (self.rng.random(a.shape) >= self.p) / (1 - self.p); a = a_raw * mask
                cache.append((z, a_raw, a, mask))
            else:
                out = z[:, 0]
        return out, cache

    def backward(self, y, cache, out):
        df = ACT[self.act][1]; L = len(self.W)
        dz = ((_sig(out) - y) / len(y))[:, None]
        gW, gb = [None] * L, [None] * L
        for i in reversed(range(L)):
            gW[i], gb[i] = cache[i][2].T @ dz, dz.sum(0)
            if i > 0:
                da = dz @ self.W[i].T
                z, a_raw, _, mask = cache[i]
                if mask is not None: da = da * mask
                dz = da * df(z, a_raw)
        return gW + gb

    def logits(self, X):     return self.forward(X)[0]
    def proba(self, X):      return _sig(self.logits(X))
    def get_state(self):     return [w.copy() for w in self.W], [b.copy() for b in self.b]
    def set_state(self, s):  self.W, self.b = [w.copy() for w in s[0]], [b.copy() for b in s[1]]

class Adam:
    def __init__(self, params, lr, wd, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.wd, self.b1, self.b2, self.eps, self.t = lr, wd, b1, b2, eps, 0
        self.m = [np.zeros_like(p) for p in params]; self.v = [np.zeros_like(p) for p in params]
    def step(self, params, grads):
        self.t += 1
        for k, (p, g) in enumerate(zip(params, grads)):
            g = g + self.wd * p
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            p -= self.lr * (self.m[k] / (1 - self.b1 ** self.t)) / (np.sqrt(self.v[k] / (1 - self.b2 ** self.t)) + self.eps)

def train_iter(hidden, D, cfg, seed):
    """Generator: yields after every epoch.  On exhaustion OR close() the best-validation weights are restored."""
    net = MLP(hidden, cfg["act"], D.nfeat, seed, cfg["dropout"])
    params = net.W + net.b; opt = Adam(params, cfg["lr"], cfg["wd"])
    rng = np.random.default_rng(seed + 1000); n = len(D.ytr); bs = min(cfg["batch"], n)
    hist = dict(train=[], val=[]); best, best_ep, best_state, bad = np.inf, 0, net.get_state(), 0
    try:
        for ep in range(1, cfg["epochs"] + 1):
            idx = rng.permutation(n)
            for s in range(0, n, bs):
                j = idx[s:s + bs]
                out, cache = net.forward(D.Xtr[j], train=True)
                opt.step(params, net.backward(D.ytr[j], cache, out))
            tl, vl = bce_logits(net.logits(D.Xtr), D.ytr), bce_logits(net.logits(D.Xva), D.yva)
            hist["train"].append(tl); hist["val"].append(vl)
            if vl < best: best, best_ep, best_state, bad = vl, ep, net.get_state(), 0
            else: bad += 1
            yield ep, hist, best_ep, best, net, bad
            if bad >= cfg["patience"]: break
    finally:
        net.set_state(best_state)

# ============================================================== METRICS (NumPy)
def rankdata(a):
    s = np.argsort(a, kind="mergesort"); inv = np.empty(s.size, int); inv[s] = np.arange(s.size)
    a_s = a[s]; obs = np.r_[True, a_s[1:] != a_s[:-1]]; dense = np.cumsum(obs)[inv]
    cnt = np.r_[np.nonzero(obs)[0], len(obs)]
    return 0.5 * (cnt[dense] + cnt[dense - 1] + 1)

def auc_roc(y, s):
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return float("nan")
    return float((rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def roc_curve(y, s):
    o = np.argsort(-s, kind="mergesort"); y = y[o]; s = s[o]
    tps, fps = np.cumsum(y), np.cumsum(1 - y)
    d = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    return np.r_[0, fps[d] / max(fps[-1], 1)], np.r_[0, tps[d] / max(tps[-1], 1)]

def metrics(y, score, cut):
    pred = (score >= cut).astype(int); yi = y.astype(int)
    cm = np.array([[np.sum((yi == i) & (pred == j)) for j in (0, 1)] for i in (0, 1)])
    def prf(c):
        tp = cm[c, c]; p = tp / max(cm[:, c].sum(), 1); r = tp / max(cm[c].sum(), 1)
        return p, r, (2 * p * r / (p + r) if p + r > 0 else 0.0)
    return dict(acc=float(np.trace(cm) / cm.sum()), cm=cm, auc=auc_roc(y, score), s=score, cut=cut, c0=prf(0), c1=prf(1))

# ============================================================== DATA
class Data: pass

def _finish(D, Xtr, ytr, Xva, yva, Xte, yte):
    mu = Xtr.mean(0); sd = Xtr.std(0); sd[sd == 0] = 1.0           # statistics from TRAIN only
    D.mu, D.sd = mu, sd
    D.Xtr, D.Xva, D.Xte = [(A - mu) / sd for A in (Xtr, Xva, Xte)]
    D.ytr, D.yva, D.yte = ytr, yva, yte; D.nfeat = Xtr.shape[1]
    _fit_baselines(D)
    return D

def make_part1(L1, L2, noise, seed):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (1500, 2)); flip = rng.random(1500) < noise
    below_L1 = X[:, 1] < L1[0] * X[:, 0] + L1[1]; above_L2 = X[:, 1] > L2[0] * X[:, 0] + L2[1]
    y = (~(below_L1 & above_L2)).astype(float); y[flip] = 1 - y[flip]
    p = rng.permutation(1500); a, b = 900, 1200
    D = Data(); D.part = 1; D.cls = ["o", "x"]; D.L1, D.L2 = L1, L2
    D.pts = (X[:, 0], X[:, 1], y); D.xlabel, D.ylabel = "roll", "yaw (phi)"; D.extent = (-1, 1, -1, 1)
    D.info = "1500 points | train/val/test = 900/300/300"
    _finish(D, X[p[:a]], y[p[:a]], X[p[a:b]], y[p[a:b]], X[p[b:]], y[p[b:]])
    return D

def simulate_flight(rng, noise, dt=0.2, g=9.81):
    v = rng.uniform(3, 6); n_seg = rng.integers(4, 8)
    typ = rng.choice([0, 1, 2], n_seg, p=[.4, .3, .3]); typ[0] = 0; typ[1] = rng.choice([1, 2])   # 0 straight, 1 left, 2 right
    tgt, lab = [], []
    for t in typ:
        n = int(rng.integers(8, 20) / dt)
        tgt += [0.0 if t == 0 else (1 if t == 1 else -1) * rng.uniform(0.08, 0.18)] * n; lab += [int(t != 0)] * n
    tgt, lab = np.array(tgt), np.array(lab); n = len(tgt)
    r = np.zeros(n)
    for k in range(1, n): r[k] = r[k - 1] + (tgt[k] - r[k - 1]) * dt / 0.8
    phi = np.arctan(v * r / g)
    psi = rng.uniform(-np.pi, np.pi) + np.cumsum(r) * dt
    vx, vy = v * np.cos(psi), v * np.sin(psi)
    x = rng.uniform(-20, 20) + np.cumsum(vx) * dt; y = rng.uniform(-20, 20) + np.cumsum(vy) * dt
    vz = np.convolve(rng.normal(0, .3, n), np.ones(5) / 5, "same"); z = 10 + np.cumsum(vz) * dt
    th = 0.03 + np.convolve(rng.normal(0, .03, n), np.ones(7) / 7, "same")
    S = np.c_[x, y, z, vx, vy, vz, phi, th, (psi + np.pi) % (2 * np.pi) - np.pi, np.gradient(phi, dt), np.gradient(th, dt), r]
    S = S + rng.normal(0, 1, S.shape) * np.array([.10, .10, .10, .05, .05, .05, .01, .01, .01, .02, .02, .025]) * noise
    return S, lab

def make_part2(n_flights, noise, seed):
    rng = np.random.default_rng(seed)
    fl = [simulate_flight(rng, noise) for _ in range(n_flights)]
    ids = rng.permutation(n_flights)
    n_tr = int(round(.70 * n_flights)); n_va = int(.15 * n_flights)             # 50 -> 35 / 7 / 8
    parts = [ids[:n_tr], ids[n_tr:n_tr + n_va], ids[n_tr + n_va:]]
    assert not (set(parts[0]) & set(parts[1])) and not (set(parts[0]) & set(parts[2])) and not (set(parts[1]) & set(parts[2]))
    cat = lambda idx: (np.vstack([fl[i][0] for i in idx]), np.concatenate([fl[i][1] for i in idx]).astype(float))
    (Xtr, ytr), (Xva, yva), (Xte, yte) = cat(parts[0]), cat(parts[1]), cat(parts[2])
    D = Data(); D.part = 2; D.cls = ["STRAIGHT", "TURN"]
    D.pts = (Xtr[::8, 6], Xtr[::8, 11], ytr[::8]); D.xlabel, D.ylabel = "roll angle phi (rad)", "yaw rate r (rad/s)"
    D.extent = (Xtr[:, 6].min(), Xtr[:, 6].max(), Xtr[:, 11].min(), Xtr[:, 11].max())
    D.info = (f"{n_flights} flights ({n_tr}/{n_va}/{n_flights-n_tr-n_va} train/val/test, disjoint) | rows "
              f"{len(ytr)}/{len(yva)}/{len(yte)}")
    return _finish(D, Xtr, ytr, Xva, yva, Xte, yte)

def slice_grid(D, n=110):
    e = D.extent; gx, gy = np.meshgrid(np.linspace(e[0], e[1], n), np.linspace(e[2], e[3], n))
    if D.part == 1:
        G = (np.c_[gx.ravel(), gy.ravel()] - D.mu) / D.sd
    else:                                                    # other ten inputs held at training mean (= 0 standardised)
        G = np.zeros((gx.size, 12)); G[:, 6] = (gx.ravel() - D.mu[6]) / D.sd[6]; G[:, 11] = (gy.ravel() - D.mu[11]) / D.sd[11]
    return G, gx.shape

# -------- baselines: Part (a) logistic regression, Part (b) linear SVM (hinge loss) --------
class Baseline:
    def __init__(self, name, W, b, kind): self.name, self.W, self.b, self.kind = name, W, b, kind
    def score(self, X):
        z = X @ self.W + self.b
        return _sig(z) if self.kind == "lr" else z
    @property
    def cut(self): return 0.5 if self.kind == "lr" else 0.0

def _fit_baselines(D, iters=400):
    X, y = D.Xtr, D.ytr; n, d = X.shape
    w, b = np.zeros(d), np.zeros(1); opt = Adam([w, b], 0.05, 0.0)             # logistic regression
    for _ in range(iters):
        g = (_sig(X @ w + b) - y) / n; opt.step([w, b], [X.T @ g + 1e-4 * w, np.array([g.sum()])])
    lr = Baseline("LogReg (a)", w.copy(), b.copy(), "lr")
    w, b = np.zeros(d), np.zeros(1); opt = Adam([w, b], 0.05, 0.0); ys = 2 * y - 1   # linear SVM
    for _ in range(iters):
        m = (1 - ys * (X @ w + b)) > 0
        opt.step([w, b], [-(X[m].T @ ys[m]) / n + 2e-3 * w, np.array([-ys[m].sum() / n])])
    D.baselines = [lr, Baseline("LinSVM (b)", w.copy(), b.copy(), "svm")]

# ============================================================== LIMIT CHECKS
def parse_arch(txt):
    t = txt.strip().lower()
    if t in ("", "none", "0", "[]", "no"): return []
    hidden = []
    for tok in re.split(r"[,\s;]+", t.strip("[]()")):
        if not tok: continue
        m = re.fullmatch(r"(\d+)x(\d+)", tok)
        if m: hidden += [int(m.group(2))] * int(m.group(1))
        elif tok.isdigit(): hidden.append(int(tok))
        else: raise ValueError(f"cannot read '{tok}'")
    if len(hidden) > LIMITS["layers"]: raise ValueError(f"{len(hidden)} hidden layers > limit {LIMITS['layers']}")
    for h in hidden:
        if not 1 <= h <= LIMITS["neurons"]: raise ValueError(f"{h} neurons outside 1..{LIMITS['neurons']}")
    return hidden

# ============================================================== GUI
PRESET = {1: dict(hidden=[2], lr=1e-2, epochs=400, batch=64, wd=0.0, patience=40),
          2: dict(hidden=[16], lr=1e-3, epochs=300, batch=64, wd=1e-4, patience=20)}
SEQ = {1: [[], [1], [2], [8, 8]], 2: [[], [16], [16, 16], [16, 16, 16]]}
MODE_NAMES = ["Part 1: Whiteboard", "Part 2: Quadcopter"]
S = dict(mode=1, hidden=[2], act="relu", data=None, runs=[], cur=None, split="val", stop=False, busy=False,
         sync=False, seed_ctr=0, contour=None)
W = {}          # widgets / axes

class Ctl:
    """Slider with a value transform (e.g. log scale)."""
    def __init__(self, fig, label, rect, vmin, vmax, init, step, to_real, fmt, cb=None):
        self.ax = fig.add_axes(rect)
        self.s = Slider(self.ax, label, vmin, vmax, valinit=init, valstep=step)
        self.s.label.set_fontsize(7); self.s.valtext.set_fontsize(7)
        self.to_real, self.fmt, self.cb = to_real, fmt, cb
        self.s.on_changed(self._chg); self._show()
    def _show(self): self.s.valtext.set_text(self.fmt(self.value()))
    def _chg(self, v):
        self._show()
        if self.cb and not S["sync"]: self.cb(self.value())
    def value(self): return self.to_real(self.s.val)
    def put(self, v):
        S["sync"] = True
        try: self.s.set_val(v)
        finally: S["sync"] = False
        self._show()
    def enable(self, on):
        self.ax.set_visible(on); self.s.set_active(on)

def status(msg, ok=True):
    W["status"].set_text(msg); W["status"].set_color("#1a6e1a" if ok else "#b00020"); W["fig"].canvas.draw_idle()

def cfg():
    return dict(lr=W["lr"].value(), epochs=int(W["epochs"].value()), batch=int(W["batch"].value()), wd=W["wd"].value(),
                dropout=W["dropout"].value(), patience=int(W["patience"].value()), seed=int(W["seed"].value()), act=S["act"])

# ---------------- drawing
def draw_arch():
    ax = W["ax_arch"]; ax.clear(); ax.axis("off")
    D = S["data"]; sizes = [D.nfeat] + S["hidden"] + [1]; L = len(sizes)
    npar = sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))
    ax.set_title(f"Network: {' -> '.join(map(str, sizes))}   ({npar} parameters)", fontsize=8)
    cap = 10; xs = np.linspace(0.08, 0.92, L) if L > 1 else [0.5]; pos = []
    for i, n in enumerate(sizes):
        k = min(n, cap); ys = np.linspace(0.78, 0.22, k) if k > 1 else np.array([0.5]); pos.append((xs[i], ys))
    segs = []
    for i in range(L - 1):
        for y1 in pos[i][1]:
            for y2 in pos[i + 1][1]: segs.append([(pos[i][0], y1), (pos[i + 1][0], y2)])
    ax.add_collection(LineCollection(segs, colors="0.6", linewidths=0.35, alpha=0.5))
    for i, n in enumerate(sizes):
        col = "#9ecae1" if i == 0 else ("#fdae6b" if i == L - 1 else "#a1d99b")
        ax.scatter([pos[i][0]] * len(pos[i][1]), pos[i][1], s=max(25, 140 - 10 * L), c=col, edgecolors="k", linewidths=0.5, zorder=3)
        if n > cap: ax.text(pos[i][0], 0.13, "...", ha="center", fontsize=9)
        lab = "input" if i == 0 else ("output\n(logit)" if i == L - 1 else S["act"])
        ax.text(pos[i][0], 0.95, f"{n}\n{lab}", ha="center", va="top", fontsize=6.5)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0.5, 0.02, "no hidden layer = logistic regression" if not S["hidden"] else "", ha="center", fontsize=7, color="0.3")
    W["fig"].canvas.draw_idle()

def _rm_contour():
    c = S["contour"]
    if c is None: return
    try: c.remove()
    except Exception:
        try:
            for cc in c.collections: cc.remove()
        except Exception: pass
    S["contour"] = None

def setup_axes():
    D = S["data"]
    ax = W["ax_main"]; ax.clear(); S["contour"] = None
    e = D.extent
    W["img"] = ax.imshow(np.full((10, 10), 0.5), extent=e, origin="lower", cmap="RdBu_r", vmin=0, vmax=1, alpha=0.45, aspect="auto")
    px, py, pc = D.pts
    for c, mk, col in [(0, "o", "tab:blue"), (1, "x", "tab:red")]:
        m = pc == c; ax.scatter(px[m], py[m], marker=mk, c=col, s=9 if D.part == 1 else 5, linewidths=0.8, label=D.cls[c], zorder=3)
    if D.part == 1:
        xs = np.array([-1, 1]); ax.plot(xs, D.L1[0] * xs + D.L1[1], "g--", lw=1.1, label="L1", zorder=4)
        ax.plot(xs, D.L2[0] * xs + D.L2[1], "m--", lw=1.1, label="L2", zorder=4)
    ax.set_xlim(e[0], e[1]); ax.set_ylim(e[2], e[3]); ax.set_xlabel(D.xlabel); ax.set_ylabel(D.ylabel)
    ax.set_title("Decision map  P(class 1)" + ("" if D.part == 1 else "  [phi,r slice, 10 inputs = mean]"), fontsize=8)
    ax.legend(fontsize=6, loc="upper right", markerscale=1.5)
    al = W["ax_loss"]; al.clear()
    W["ln_tr"], = al.plot([], [], label="train BCE"); W["ln_va"], = al.plot([], [], label="validation BCE")
    W["ln_best"] = al.axvline(0, color="k", ls="--", lw=1, visible=False, label="best epoch")
    al.set_xlabel("epoch"); al.set_ylabel("binary cross-entropy"); al.set_title("Learning curves", fontsize=8); al.legend(fontsize=6)
    al.grid(alpha=0.25)
    blank_eval(); draw_table(); draw_arch()
    W["fig"].canvas.draw_idle()

def update_map(net):
    D = S["data"]; G, shp = slice_grid(D)
    W["img"].set_data(net.proba(G).reshape(shp))
    _rm_contour(); gx = np.linspace(D.extent[0], D.extent[1], shp[1]); gy = np.linspace(D.extent[2], D.extent[3], shp[0])
    try: S["contour"] = W["ax_main"].contour(gx, gy, net.proba(G).reshape(shp), levels=[0.5], colors="k", linewidths=1.4, zorder=5)
    except Exception: S["contour"] = None

def update_curves(hist, best_ep, best_val):
    al = W["ax_loss"]; ep = np.arange(1, len(hist["train"]) + 1)
    W["ln_tr"].set_data(ep, hist["train"]); W["ln_va"].set_data(ep, hist["val"])
    if best_ep: W["ln_best"].set_xdata([best_ep, best_ep]); W["ln_best"].set_visible(True)
    al.relim(); al.autoscale_view()
    al.set_title(f"epoch {len(ep)} | best epoch {best_ep} | best val loss {best_val:.4f}", fontsize=8)

def blank_eval():
    for k, t in (("ax_cm", "Confusion matrix"), ("ax_roc", "ROC curve")):
        a = W[k]; a.clear(); a.set_title(t, fontsize=8)
    W["ax_roc"].plot([0, 1], [0, 1], "k:", lw=0.8); W["ax_roc"].set_xlabel("false positive rate"); W["ax_roc"].set_ylabel("true positive rate")

def draw_eval(run):
    D = S["data"]; sp = S["split"]
    X, y = (D.Xva, D.yva) if sp == "val" else (D.Xte, D.yte)
    m = run["val"] if sp == "val" else run["test"]
    ac = W["ax_cm"]; ac.clear(); ac.grid(False); C = m["cm"]
    ac.imshow(C, cmap="Blues")
    for i in range(2):
        for j in range(2): ac.text(j, i, str(C[i, j]), ha="center", va="center", fontsize=12, color="w" if C[i, j] > C.max() / 2 else "k")
    ac.set_xticks([0, 1]); ac.set_xticklabels(D.cls); ac.set_yticks([0, 1]); ac.set_yticklabels(D.cls)
    ac.set_xlabel("predicted"); ac.set_ylabel("true")
    ac.set_title(f"{sp.upper()} confusion | {run['name']} | acc {m['acc']:.3f}\nP/R/F1 class1: "
                 f"{m['c1'][0]:.2f}/{m['c1'][1]:.2f}/{m['c1'][2]:.2f}", fontsize=7)
    ar = W["ax_roc"]; ar.clear(); ar.plot([0, 1], [0, 1], "k:", lw=0.8)
    for bsl, ls in zip(D.baselines, ["--", "-."]):
        f, t = roc_curve(y, bsl.score(X)); ar.plot(f, t, ls, lw=1, label=f"{bsl.name} AUC {auc_roc(y, bsl.score(X)):.3f}")
    f, t = roc_curve(y, m["s"]); ar.plot(f, t, lw=1.8, label=f"{run['name']} AUC {m['auc']:.3f}")
    ar.set_xlabel("false positive rate"); ar.set_ylabel("true positive rate"); ar.set_title(f"ROC ({sp})", fontsize=8); ar.legend(fontsize=6, loc="lower right")

def draw_table():
    D = S["data"]; at = W["ax_tab"]; at.clear(); at.axis("off")
    ln = ["name           par  ep  vLoss  vAcc  tAcc", "-" * 45]
    for b in D.baselines:
        v = metrics(D.yva, b.score(D.Xva), b.cut)["acc"]
        t = S.setdefault("btest", {}).get((id(D), b.name))
        ln.append(f"{b.name:<13}{len(b.W)+1:>4}   -      -  {v:.3f}  {('%.3f' % t) if t is not None else '  -  '}")
    if S["runs"]:
        bi = int(np.argmin([r["best_val"] for r in S["runs"]]))
    for i, r in enumerate(S["runs"]):
        nm = f"#{r['id']} {','.join(map(str, r['hidden'])) or 'none'}"[:13]
        ta = f"{r['test']['acc']:.3f}" if r["test"] else "  -  "
        ln.append(f"{nm:<13}{r['params']:>4}{r['best_ep']:>4}  {r['best_val']:.4f}  {r['val']['acc']:.3f}  {ta}{' *' if i == bi else ''}")
    ln += ["", "* = lowest validation loss (selection uses", "  VALIDATION only; TEST is evaluated on demand)", ""] + D.info.split(" | ")
    at.text(0.0, 1.0, "\n".join(ln[-30:]), family="monospace", fontsize=6.3, va="top", ha="left", transform=at.transAxes)
    at.set_title("Session comparison", fontsize=8)

# ---------------- training
def do_train(hidden, label_extra=""):
    D = S["data"]; c = cfg()
    if S["busy"]: return
    S["busy"], S["stop"] = True, False
    n_par = sum(a * b + b for a, b in zip([D.nfeat] + hidden, hidden + [1]))
    if n_par > len(D.ytr): status(f"warning: {n_par} parameters > {len(D.ytr)} training rows (overfitting risk)", False)
    else: status(f"training {hidden or 'no hidden layer'} ...")
    gen = train_iter(hidden, D, c, c["seed"]); last = 0.0; res = None
    try:
        for ep, hist, bep, bval, net, bad in gen:
            res = (ep, hist, bep, bval, net, bad)
            if time.time() - last > 0.12 or bad >= c["patience"] or ep == c["epochs"]:
                update_curves(hist, bep, bval); update_map(net); W["fig"].canvas.draw_idle(); plt.pause(0.001); last = time.time()
            if S["stop"] or not plt.fignum_exists(W["fig"].number): break
    finally:
        gen.close()
    S["busy"] = False
    if res is None or not plt.fignum_exists(W["fig"].number): return
    ep, hist, bep, bval, net, bad = res
    update_curves(hist, bep, bval); update_map(net)
    pv = net.proba(D.Xva)
    run = dict(id=len(S["runs"]) + 1, hidden=list(hidden), net=net, params=net.n_params, best_ep=bep, best_val=bval,
               val=metrics(D.yva, pv, 0.5), test=None, name=f"#{len(S['runs'])+1} {','.join(map(str, hidden)) or 'none'}")
    S["runs"].append(run); S["cur"] = run; S["split"] = "val"
    draw_eval(run); draw_table()
    why = "stopped by you" if S["stop"] else ("early stopping" if bad >= c["patience"] else "max epochs")
    status(f"{run['name']}: {why} after {ep} epochs | best epoch {bep} (weights restored) | val loss {bval:.4f} | val acc {run['val']['acc']:.3f}")
    W["fig"].canvas.draw_idle()

def on_train(_):
    if not S["busy"]: do_train(S["hidden"])

def on_stop(_):
    S["stop"] = True

def on_seq(_):
    if S["busy"]: return
    S["stop"] = False
    for h in SEQ[S["mode"]]:
        set_arch(h)
        do_train(h)
        if S["stop"] or not plt.fignum_exists(W["fig"].number): break

def on_test(_):
    D = S["data"]
    if S["busy"]: return
    if not S["runs"]: status("train at least one model first", False); return
    n = 0
    for r in S["runs"]:
        if r["test"] is None: r["test"] = metrics(D.yte, r["net"].proba(D.Xte), 0.5); n += 1
    for b in D.baselines: S["btest"][(id(D), b.name)] = metrics(D.yte, b.score(D.Xte), b.cut)["acc"]
    S["split"] = "test"; draw_eval(S["cur"]); draw_table()
    status(f"TEST evaluated once for {n} new model(s) (choices frozen). Current: {S['cur']['name']} test acc {S['cur']['test']['acc']:.3f}")
    W["fig"].canvas.draw_idle()

def on_reset(_=None):
    if S["busy"]: S["stop"] = True
    S["runs"], S["cur"], S["split"] = [], None, "val"
    setup_axes(); status("session cleared")

def regen(_=None):
    if S["busy"]: return
    S["seed_ctr"] += 1; build_data(); on_reset(); status("new data generated; session cleared")

def build_data():
    if S["mode"] == 1:
        S["data"] = make_part1((W["l1s"].value(), W["l1i"].value()), (W["l2s"].value(), W["l2i"].value()), W["lnoise"].value(), 7 + S["seed_ctr"])
    else:
        S["data"] = make_part2(int(W["flights"].value()), W["dnoise"].value(), 2026 + S["seed_ctr"])

def on_line_change(_):
    if S["mode"] == 1 and not S["busy"]:
        build_data(); S["runs"], S["cur"], S["split"] = [], None, "val"; setup_axes()
        status("lines/noise changed -> data re-labelled, session cleared")

# ---------------- architecture controls
def set_arch(hidden, source="code"):
    S["hidden"] = list(hidden)
    S["sync"] = True
    try:
        if source != "text": W["tb"].set_val(",".join(map(str, hidden)) if hidden else "none")
    finally: S["sync"] = False
    W["layers"].put(len(hidden))
    if hidden: W["neurons"].put(np.log2(hidden[0]) if (hidden[0] & (hidden[0] - 1)) == 0 else round(np.log2(hidden[0])))
    draw_arch()

def on_text(txt):
    if S["sync"]: return
    try: h = parse_arch(txt)
    except ValueError as e: status(f"LIMIT/format error: {e}", False); return
    set_arch(h, "text"); status(f"architecture set: {h or 'no hidden layer'}")

def on_slider_arch(_):
    L, w = int(W["layers"].value()), int(W["neurons"].value())
    set_arch([w] * L, "slider")
    status(f"architecture set: {S['hidden'] or 'no hidden layer'}")

def on_act(label):
    S["act"] = label; draw_arch()

def set_mode(label):
    if S["busy"]: S["stop"] = True
    m = 1 if label == MODE_NAMES[0] else 2; S["mode"] = m; P = PRESET[m]
    for w in ("l1s", "l1i", "l2s", "l2i", "lnoise"): W[w].enable(m == 1)
    for w in ("dnoise", "flights"): W[w].enable(m == 2)
    W["lr"].put(np.log10(P["lr"])); W["epochs"].put(P["epochs"]); W["batch"].put(np.log2(P["batch"]))
    W["wd"].put(P["wd"]); W["patience"].put(P["patience"])
    S["runs"], S["cur"], S["split"] = [], None, "val"
    status("generating data ..." if m == 2 else "ready"); W["fig"].canvas.draw_idle()
    build_data(); S["hidden"] = list(P["hidden"]); setup_axes(); set_arch(P["hidden"])
    status(("Part 1: move L1/L2, change layers/neurons, press Train.  Try 'none' (fails) then '2' (works)." if m == 1 else
            "Part 2: press 'Run sequence' (0,1,2,3 hidden) then 'Evaluate TEST'. Compare with LogReg/SVM in the table."))

# ---------------- build window
def build_gui():
    fig = plt.figure(figsize=(17, 9.2)); W["fig"] = fig
    try: fig.canvas.manager.set_window_title("LAB-8 MLP Live Studio")
    except Exception: pass
    fig.text(0.012, 0.975, "LAB-8  MLP (ANN) Live Studio", fontsize=11, weight="bold")
    X0, WID = 0.095, 0.13
    # mode + activation radios
    W["ax_mode"] = fig.add_axes([0.008, 0.865, 0.125, 0.085]); W["ax_mode"].set_title("part", fontsize=7)
    W["r_mode"] = RadioButtons(W["ax_mode"], MODE_NAMES, active=0)
    W["ax_act"] = fig.add_axes([0.14, 0.855, 0.115, 0.095]); W["ax_act"].set_title("activation", fontsize=7)
    W["r_act"] = RadioButtons(W["ax_act"], ACTS, active=0)
    for a in ("r_mode", "r_act"):
        for t in W[a].labels: t.set_fontsize(7)
    # architecture
    axt = fig.add_axes([X0, 0.815, 0.16, 0.030]); W["tb"] = TextBox(axt, "hidden ", initial="2"); W["tb"].label.set_fontsize(7)
    fig.text(0.012, 0.795, "e.g. 16,16 | 3x16 | 32,16,8 | none   (max 10 layers, 1-512 neurons)", fontsize=6, color="0.35")
    y = 0.755; st = 0.036
    mk = lambda lab, v0, v1, init, step, tr, fmt, cb=None: Ctl(fig, lab, [X0, y, WID, 0.024], v0, v1, init, step, tr, fmt, cb)
    W["layers"] = mk("layers", 0, LIMITS["layers"], 1, 1, lambda v: v, lambda v: f"{int(v)}", on_slider_arch); y -= st
    W["neurons"] = mk("neurons", 0, 9, 1, 1, lambda v: 2 ** int(round(v)), lambda v: f"{int(v)}", on_slider_arch); y -= st
    W["lr"] = mk("lr", -5, 0, -2, 0.1, lambda v: 10 ** v, lambda v: f"{v:.1e}"); y -= st
    W["epochs"] = mk("max epochs", 1, LIMITS["epochs"], 400, 1, lambda v: v, lambda v: f"{int(v)}"); y -= st
    W["batch"] = mk("batch", 0, 12, 6, 1, lambda v: 2 ** int(round(v)), lambda v: f"{int(v)}"); y -= st
    W["wd"] = mk("weight decay", 0, 0.1, 0.0, 0.0001, lambda v: v, lambda v: f"{v:.4f}"); y -= st
    W["dropout"] = mk("dropout", 0, 0.9, 0.0, 0.05, lambda v: v, lambda v: f"{v:.2f}"); y -= st
    W["patience"] = mk("patience", 1, 200, 40, 1, lambda v: v, lambda v: f"{int(v)}"); y -= st
    W["seed"] = mk("seed", 0, 99, 0, 1, lambda v: v, lambda v: f"{int(v)}"); y -= st + 0.012
    fig.text(0.012, y + 0.028, "data controls", fontsize=7, color="0.35")
    y0 = y
    W["l1s"] = Ctl(fig, "L1 slope", [X0, y, WID, 0.024], -3, 3, -0.8, 0.05, lambda v: v, lambda v: f"{v:.2f}", on_line_change); y -= st
    W["l1i"] = Ctl(fig, "L1 icpt", [X0, y, WID, 0.024], -1, 1, 0.2, 0.05, lambda v: v, lambda v: f"{v:.2f}", on_line_change); y -= st
    W["l2s"] = Ctl(fig, "L2 slope", [X0, y, WID, 0.024], -3, 3, -0.1, 0.05, lambda v: v, lambda v: f"{v:.2f}", on_line_change); y -= st
    W["l2i"] = Ctl(fig, "L2 icpt", [X0, y, WID, 0.024], -1, 1, -0.2, 0.05, lambda v: v, lambda v: f"{v:.2f}", on_line_change); y -= st
    W["lnoise"] = Ctl(fig, "label noise", [X0, y, WID, 0.024], 0, 0.3, 0.0, 0.01, lambda v: v, lambda v: f"{v:.2f}", on_line_change); y -= st
    W["dnoise"] = Ctl(fig, "noise x", [X0, y0, WID, 0.024], 0, 3, 1.0, 0.1, lambda v: v, lambda v: f"{v:.1f}")
    W["flights"] = Ctl(fig, "flights", [X0, y0 - st, WID, 0.024], 10, 500, 50, 10, lambda v: v, lambda v: f"{int(v)}")
    # buttons
    def btn(x, yy, label, cb, color="0.88"):
        b = Button(fig.add_axes([x, yy, 0.118, 0.034]), label, color=color, hovercolor="0.7"); b.label.set_fontsize(8); b.on_clicked(cb); return b
    yb = 0.185
    W["b1"] = btn(0.010, yb, "TRAIN", on_train, "#b7e4b7");              W["b2"] = btn(0.138, yb, "STOP", on_stop, "#f4b6b6"); yb -= 0.045
    W["b3"] = btn(0.010, yb, "Run sequence 0/1/2/3", on_seq);            W["b4"] = btn(0.138, yb, "Evaluate TEST (once)", on_test, "#ffe9a8"); yb -= 0.045
    W["b5"] = btn(0.010, yb, "Regenerate data", regen);                  W["b6"] = btn(0.138, yb, "Reset session", on_reset)
    W["status"] = fig.text(0.012, 0.012, "", fontsize=7.5, color="#1a6e1a")
    # plot grid
    gs = fig.add_gridspec(2, 3, left=0.325, right=0.985, top=0.945, bottom=0.085, wspace=0.27, hspace=0.34)
    for k, (r, c) in dict(ax_main=(0, 0), ax_loss=(0, 1), ax_arch=(0, 2), ax_cm=(1, 0), ax_roc=(1, 1), ax_tab=(1, 2)).items():
        W[k] = fig.add_subplot(gs[r, c])
    # callbacks
    W["tb"].on_submit(on_text); W["r_act"].on_clicked(on_act); W["r_mode"].on_clicked(set_mode)
    set_mode(MODE_NAMES[0])
    return fig

def main():
    if matplotlib.get_backend().lower() in ("agg", "pdf", "svg", "ps", "cairo", "template") and not os.environ.get("MPLBACKEND"):
        print("No interactive matplotlib backend found.  Install one, e.g.:  sudo apt install python3-tk   (or pip install PyQt5)")
    build_gui(); plt.show()

if __name__ == "__main__":
    main()
