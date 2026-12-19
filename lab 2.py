"""
SLAM Grid Simulator v2  (pose = x, y, heading)
================================================
- Sensor accurate hai (FOV scan hamesha true data deta hai), error sirf robot POSE me hai.
- Drift RANDOM hota hai. Jab drift aata hai to random type chunta hai:
      * position    -> cartesian slip (dx, dy) random, 1..Max slip cells
      * orientation -> heading random 90/180/270 deg ghoom jati hai (robot ghalat taraf chal parta hai
                       aur scan bhi ghumi hui frame me aata hai)
      * both        -> dono ek sath
- Scan matching ab shift (sx,sy) AUR rotation (0/90/180/270) dono search karta hai,
  yani position + orientation dono estimate/correct hote hain.
- Panels (sab live):  TRUE map | ESTIMATED map | Perception scan | map patch before/after correction
  + matching table + drift added vs error estimated + pose error plot.
- Recovery: agar frontier na mile to robot wapas jaa ke shak wali (single-seen) deewaron ko dobara scan
  karta hai; stall ho jaye to random escape moves. Tab hi "complete" hota hai jab kuch bacha na ho.

Run:  python slam_sim.py
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox
from collections import deque

DIRS = [(1, 0), (0, 1), (-1, 0), (0, -1)]      # heading 0=E 1=S 2=W 3=N   (y neeche ki taraf barhta hai)
HNAME = ["E", "S", "W", "N"]
TEXT_MAX = 25                                   # itne grid tak har cell me value text dikhao
STALL_ESCAPE = 40
STALL_GIVEUP = 250


def rot_arr(I, J, k):
    k %= 4
    if k == 0:
        return I, J
    if k == 1:
        return -J, I
    if k == 2:
        return -I, -J
    return J, -I


def hdiff(a, b):
    d = (a - b) % 4
    return min(d, 4 - d)


# ----------------------------------------------------------------------
class SlamSim:
    def __init__(self):
        self.val_unexplored, self.val_free, self.val_obstacle, self.val_robot = "-1", "0", "1", "R"
        self.N = 20
        self.obstacle_pct = 25.0
        self.seed = -1                 # -1 = har baar random world
        self.fov = 5
        self.drift_pct = 20.0
        self.max_slip = 1
        self.search_R = 4
        self.penalty = 0.1
        self.rot_penalty = 0.3
        self.margin = 0.5
        self.drift_mode = "random"      # random / position / orientation / both
        self.max_rot = 2               # orientation drift: 1 = +-90deg, 2 = +-90 ya +-180deg
        self.force_next = False        # 'Force drift' button: agla step pe drift zaroor
        self.err_limit = 2.0           # robot ka apna uncertainty (sigma) is se upar gaya to relocalize mode
        self.rng = np.random.default_rng()
        self.generate_world()

    # -- helpers -----------------------------------------------------------
    def half(self):
        f = int(self.fov)
        if f % 2 == 0:
            f += 1
        f = max(1, min(15, f))
        self.fov = f
        return f // 2

    def win(self):
        h = self.half()
        I, J = np.meshgrid(np.arange(-h, h + 1), np.arange(-h, h + 1))
        return I.ravel(), J.ravel()

    def obs_arr(self, xs, ys):
        N = self.N
        inb = (xs >= 0) & (xs < N) & (ys >= 0) & (ys < N)
        out = np.full(xs.shape, 2, dtype=np.int8)
        out[inb] = np.where(self.world[ys[inb], xs[inb]] > 0, 2, 1)
        return out

    def patch(self, cx, cy, RI, RJ):
        N = self.N
        a, b = cx + RI, cy + RJ
        ok = (a >= 0) & (a < N) & (b >= 0) & (b < N)
        m = np.zeros(a.shape, dtype=np.int8)
        m[ok] = self.map[b[ok], a[ok]]
        return m

    # -- setup -------------------------------------------------------------
    def generate_world(self):
        seed = int(self.seed)
        if seed < 0:
            seed = int(np.random.SeedSequence().entropy % (2 ** 31))
        self.used_seed = seed
        self.rng = np.random.default_rng(seed)
        N = self.N
        self.world = (self.rng.random((N, N)) < self.obstacle_pct / 100.0).astype(np.uint8)
        self.place_robot()

    def place_robot(self):
        N = self.N
        h = self.half()
        self.map = np.zeros((N, N), dtype=np.int8)         # 0 unexplored, 1 free, 2 obstacle
        self.conf = np.zeros((N, N), dtype=np.int16)       # kitni baar same value confirm hui
        self.visited = np.zeros((N, N), dtype=bool)
        self.tx = self.ty = self.ex = self.ey = N // 2
        self.tk = self.ek = 0
        c = max(h, 1)
        self.world[max(0, self.ty - c):self.ty + c + 1, max(0, self.tx - c):self.tx + c + 1] = 0
        self.done = False
        self.steps = 0
        self.stall = 0
        self.verify_round = 0
        self.verify_visited = np.zeros((N, N), dtype=bool)
        self.round_changes = 0
        self.cum_drift_cells = 0
        self.cum_drift_rot = 0
        self.n_drifts = 0
        self.n_by_type = {"position": 0, "orientation": 0, "both": 0}
        self.events = []                 # har drift ka record
        self.last_drift_step = None
        self.sigma = 0.0                 # robot ka andaza: uncertainty (cells)
        self.reloc = False
        self.reloc_steps = 0
        self.n_reloc_steps = 0
        self.hist_sigma = [0.0]
        self.err_hist_all = [0.0]
        self.pathT = [(self.tx, self.ty)]
        self.pathE = [(self.ex, self.ey)]
        self.hist_before, self.hist_after, self.hist_head = [0.0], [0.0], [0.0]
        self.hist_acc, self.hist_cov = [], []
        self.n_corr = self.n_helped = self.n_hurt = 0
        self.cum_corr_cells = self.cum_corr_rot = 0
        self.last_pred, self.last_corr = None, (0, 0, 0, False)
        I, J = self.win()
        z = self.obs_arr(self.tx + I, self.ty + J)
        self.write_map(z)
        self.record_acc()
        self.visited[self.ey, self.ex] = True
        side = 2 * h + 1
        self.last_z = z.reshape(side, side)
        self.patch_pred = self.last_z.copy()
        self.patch_corr = self.last_z.copy()
        self.log_text = (f"Grid {N}x{N}  seed={self.used_seed}  start=({self.tx},{self.ty}) heading E.\n"
                         f"Initial {side}x{side} scan map me store. Step / Run dabao.")

    def write_map(self, z):
        N = self.N
        I, J = self.win()
        RI, RJ = rot_arr(I, J, self.ek)
        a, b = self.ex + RI, self.ey + RJ
        ok = (a >= 0) & (a < N) & (b >= 0) & (b < N)
        aa, bb, vals = a[ok], b[ok], z[ok]
        old = self.map[bb, aa]
        same = old == vals
        self.round_changes += int(((old != vals)).sum())
        self.conf[bb, aa] = np.where(same, self.conf[bb, aa] + 1, 1)
        self.map[bb, aa] = vals
        return int(ok.sum())

    # -- planning ------------------------------------------------------------
    def frontier_mask(self):
        N, h = self.N, self.half()
        unk = (self.map == 0).astype(np.int32)
        ii = np.pad(unk.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        ys, xs = np.mgrid[0:N, 0:N]
        y0, y1 = np.clip(ys - h, 0, N), np.clip(ys + h + 1, 0, N)
        x0, x1 = np.clip(xs - h, 0, N), np.clip(xs + h + 1, 0, N)
        s = ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]
        return (s > 0) & (self.map == 1)

    def doubt_mask(self):
        """Free cells jinke sath ki deewar sirf ek baar dekhi gayi (drift ki wajah se phantom ho sakti hai)."""
        weak = (self.map == 2) & (self.conf < 2)
        adj = np.zeros_like(weak)
        adj[1:] |= weak[:-1]
        adj[:-1] |= weak[1:]
        adj[:, 1:] |= weak[:, :-1]
        adj[:, :-1] |= weak[:, 1:]
        return (self.map == 1) & adj & (~self.visited)

    def landmark_mask(self):
        """Relocalize ke liye: aisi free cells jinka poora FOV window known ho aur us me kam az kam 2 obstacle hon
        (feature-rich = scan matching strong hoti hai)."""
        N, h = self.N, self.half()
        ys, xs = np.mgrid[0:N, 0:N]
        y0, y1 = np.clip(ys - h, 0, N), np.clip(ys + h + 1, 0, N)
        x0, x1 = np.clip(xs - h, 0, N), np.clip(xs + h + 1, 0, N)

        def box(a):
            ii = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            return ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]
        unk = box((self.map == 0).astype(np.int32))
        obs = box((self.map == 2).astype(np.int32))
        return (self.map == 1) & (unk == 0) & (obs >= 2)

    def verify_mask(self):
        """Verification sweep: har deewar ke sath wali free cell ek baar (is round me) dobara visit karo."""
        obs = self.map == 2
        adj = np.zeros_like(obs)
        adj[1:] |= obs[:-1]; adj[:-1] |= obs[1:]; adj[:, 1:] |= obs[:, :-1]; adj[:, :-1] |= obs[:, 1:]
        return (self.map == 1) & adj & (~self.verify_visited)

    def bfs(self, goal):
        N = self.N
        start = (self.ex, self.ey)
        prev = {start: None}
        q = deque([start])
        while q:
            c = q.popleft()
            if c != start and goal[c[1], c[0]]:
                node = c
                while prev[node] != start:
                    node = prev[node]
                return (node[0] - start[0], node[1] - start[1]), c
            for dx, dy in DIRS:
                a, b = c[0] + dx, c[1] + dy
                if 0 <= a < N and 0 <= b < N and (a, b) not in prev and self.map[b, a] == 1:
                    prev[(a, b)] = c
                    q.append((a, b))
        return None

    def plan(self):
        """returns (u, mode, target) ya None"""
        if self.stall >= STALL_GIVEUP:
            return None
        if self.reloc:
            r = self.bfs(self.landmark_mask())
            if r:
                return r[0], "relocalize", r[1]
        order = ["doubt", "frontier"] if self.stall >= STALL_ESCAPE else ["frontier", "doubt"]
        for kind in order:
            goal = self.frontier_mask() if kind == "frontier" else self.doubt_mask()
            r = self.bfs(goal)
            if r:
                return r[0], ("explore" if kind == "frontier" else "recover"), r[1]
        # frontier + shak wali deewaren khatam: verification sweeps (max 3 rounds) jab tak map stable na ho
        while self.verify_round < 3:
            r = self.bfs(self.verify_mask())
            if r:
                return r[0], "verify", r[1]
            if self.round_changes == 0 and self.verify_round >= 1:
                break
            self.verify_round += 1
            self.verify_visited[:] = False
            self.round_changes = 0
            for kind in ("frontier", "doubt"):
                rr = self.bfs(self.frontier_mask() if kind == "frontier" else self.doubt_mask())
                if rr:
                    return rr[0], ("explore" if kind == "frontier" else "recover"), rr[1]
        if self.stall >= STALL_ESCAPE:
            opts = []
            for dx, dy in DIRS:
                a, b = self.ex + dx, self.ey + dy
                if 0 <= a < self.N and 0 <= b < self.N and self.map[b, a] == 1:
                    opts.append((dx, dy))
            if opts:
                return opts[int(self.rng.integers(len(opts)))], "escape", None
        return None

    # -- true robot motion -----------------------------------------------------
    def move_true(self, dx, dy):
        a, b = self.tx + dx, self.ty + dy
        if 0 <= a < self.N and 0 <= b < self.N and not self.world[b, a]:
            self.tx, self.ty = a, b

    # -- one SLAM step -----------------------------------------------------------
    def step(self):
        if self.done:
            return False
        pl = self.plan()
        if pl is None:
            self.done = True
            wrong = self.wrong_cells()
            why = "no-progress limit hit" if self.stall >= STALL_GIVEUP else "no frontier / no doubtful wall left"
            self.log_text += (f"\n\nEXPLORATION COMPLETE ({why}).  known={self.known_pct():.1f}%  "
                              f"wrong cells in estimated map={wrong}")
            return False
        u, mode, target = pl
        self.steps += 1
        h, R = self.half(), int(self.search_R)
        pen, rpen, mg = float(self.penalty), float(self.rot_penalty), float(self.margin)
        known_before = int(np.count_nonzero(self.map))
        cmd = DIRS.index(u)

        # ---- TRUE motion + RANDOM drift ------------------------------------
        tx0, ty0, tk0 = self.tx, self.ty, self.tk
        dtype, d_rot, slip = "none", 0, (0, 0)
        true_head = cmd
        forced, self.force_next = self.force_next, False
        if forced or self.rng.random() < self.drift_pct / 100.0:
            if self.drift_mode in ("position", "orientation", "both"):
                dtype = self.drift_mode
            else:
                dtype = str(self.rng.choice(["position", "orientation", "both"]))
            if dtype in ("orientation", "both"):
                d_rot = int(self.rng.integers(1, max(1, min(2, int(self.max_rot))) + 1))
                if self.rng.random() < 0.5:
                    d_rot = -d_rot
                true_head = (cmd + d_rot) % 4
        self.move_true(*DIRS[true_head])
        if dtype in ("position", "both"):
            m = max(1, int(self.max_slip))
            while slip == (0, 0):
                slip = (int(self.rng.integers(-m, m + 1)), int(self.rng.integers(-m, m + 1)))
            for _ in range(abs(slip[0])):
                self.move_true(int(np.sign(slip[0])), 0)
            for _ in range(abs(slip[1])):
                self.move_true(0, int(np.sign(slip[1])))
        self.tk = true_head
        exp_pos = (tx0 + u[0], ty0 + u[1])                  # jahan bina drift ke pohanchta
        drift_vec = (self.tx - exp_pos[0], self.ty - exp_pos[1])
        drifted = dtype != "none"
        if drifted:
            self.n_drifts += 1
            self.n_by_type[dtype] += 1
            self.last_drift_step = self.steps
        self.cum_drift_cells += abs(drift_vec[0]) + abs(drift_vec[1])
        self.cum_drift_rot += hdiff(true_head, cmd)

        # ---- 1 PREDICT ---------------------------------------------------------
        px, py = self.ex + u[0], self.ey + u[1]
        pk = cmd

        # ---- 2 OBSERVE (accurate scan, robot frame, TRUE pose) --------------------
        I, J = self.win()
        RS = [rot_arr(I, J, k) for k in range(4)]
        z = self.obs_arr(self.tx + RS[true_head][0], self.ty + RS[true_head][1])
        side = 2 * h + 1

        # ---- 3 MATCH: shift x rotation search (consistent match na mile to radius barha do) ----
        def match(Rr):
            # baseline = predicted pose (koi correction nahi)
            m0 = self.patch(px, py, *RS[pk])
            k0 = m0 != 0
            n0_ = int(k0.sum())
            ag0 = int((m0[k0] == z[k0]).sum())
            d0_ = n0_ - ag0
            s0_ = ag0 - d0_
            self._u0 = ag0 - 5 * d0_
            out = []
            for dk in range(4):
                kc = (pk + dk) % 4
                RI, RJ = RS[kc]
                for sy in range(-Rr, Rr + 1):
                    for sx in range(-Rr, Rr + 1):
                        cx, cy = px + sx, py + sy
                        if not (0 <= cx < self.N and 0 <= cy < self.N):
                            continue
                        m = self.patch(cx, cy, RI, RJ)
                        kn = m != 0
                        n = int(kn.sum())
                        agree = int((m[kn] == z[kn]).sum())
                        dis = n - agree
                        cost = pen * (abs(sx) + abs(sy)) + rpen * min(dk, 4 - dk)
                        # utility: agree - 3*mismatch, expected-overlap se door jaana aur prediction se door jaana penalize
                        u = agree - 5 * dis - 0.1 * abs(n - n0_) - cost
                        out.append((u, agree - dis, sx, sy, dk, n, cost, dis))
            out.sort(key=lambda c: -c[0])
            return out, s0_, n0_, d0_

        cands, s0, n0, d0 = match(R)
        R_used = R
        if d0 > 0 and (not cands or cands[0][7] > 0.15 * max(1, cands[0][5])):
            # koi consistent match nahi: search radius ko robot ke accumulated uncertainty (sigma) ke hisab se barhao
            R_used = int(min(12, R + max(1, np.ceil(self.sigma))))
            if R_used > R:
                cands, s0, n0, d0 = match(R_used)
        best = cands[0]
        u0 = self._u0                                        # baseline utility (agree - 5*dis)
        # correction sirf tab jab: predicted pose inconsistent ho, best candidate kaafi overlap wala aur (lagbhag)
        # consistent ho (<=15% mismatch, map noise ke liye thodi tolerance), aur baseline se margin se behtar ho
        if (d0 > 0 and best[5] >= 0.3 * side * side and best[7] <= 0.15 * best[5]
                and best[0] > u0 + mg):
            csx, csy, cdk = best[2], best[3], best[4]
            corrected = True
        else:
            csx = csy = cdk = 0
            corrected = False

        # ---- 4 CORRECT ------------------------------------------------------------------
        dxb, dyb = self.tx - px, self.ty - py
        err_before = float(np.hypot(dxb, dyb))
        head_before = hdiff(true_head, pk)
        self.patch_pred = self.patch(px, py, *RS[pk]).reshape(side, side)
        self.ex, self.ey, self.ek = px + csx, py + csy, (pk + cdk) % 4
        dxa, dya = self.tx - self.ex, self.ty - self.ey
        err_after = float(np.hypot(dxa, dya))
        head_after = hdiff(true_head, self.ek)
        self.patch_corr = self.patch(self.ex, self.ey, *RS[self.ek]).reshape(side, side)
        self.last_pred, self.last_corr = (px, py), (csx, csy, cdk * 90, corrected)
        if corrected:
            self.n_corr += 1
            self.cum_corr_cells += abs(csx) + abs(csy)
            self.cum_corr_rot += min(cdk, 4 - cdk)
            sb, sa = err_before + 0.5 * head_before, err_after + 0.5 * head_after
            if sa < sb - 1e-9:
                self.n_helped += 1
            elif sa > sb + 1e-9:
                self.n_hurt += 1

        # ---- 4b ERROR CONTROL: robot ka apna uncertainty (sigma) -----------------------------
        # sigma har step barhta hai (expected drift), aur strong/consistent scan match pe ghatta hai.
        # sigma > Err limit  =>  RELOCALIZE mode: known, feature-rich jagah pe chal ke scans se pose pakka karo.
        ov_frac_best = best[5] / float(side * side)
        ov_frac_0 = n0 / float(side * side)
        self.sigma += (self.drift_pct / 100.0) * (0.7 * max(1, int(self.max_slip)) + 1.0)
        if corrected and ov_frac_best >= 0.4:
            self.sigma = 0.5
        elif d0 == 0 and ov_frac_0 >= 0.6:
            self.sigma *= 0.6
        elif d0 > 0 and not corrected:
            self.sigma += 1.0
        lim = max(0.5, float(self.err_limit))
        if not self.reloc and self.sigma > lim:
            self.reloc, self.reloc_steps = True, 0
        elif self.reloc:
            self.reloc_steps += 1
            self.n_reloc_steps += 1
            if self.sigma < 0.5 * lim or self.reloc_steps > 30:
                self.reloc = False
                if self.reloc_steps > 30:
                    self.sigma = 0.5 * lim

        # ---- 5 MAP UPDATE -------------------------------------------------------------------
        nwr = self.write_map(z)
        self.visited[self.ey, self.ex] = True
        self.verify_visited[self.ey, self.ex] = True
        self.last_z = z.reshape(side, side)
        self.pathT.append((self.tx, self.ty))
        self.pathE.append((self.ex, self.ey))
        self.hist_before.append(err_before)
        self.hist_after.append(err_after)
        self.hist_head.append(head_after * 90)
        self.hist_sigma.append(self.sigma)
        self.record_acc()
        known_after = int(np.count_nonzero(self.map))
        if mode == "relocalize":
            pass                                             # relocalize me stall count nahi hota
        else:
            self.stall = 0 if known_after > known_before else self.stall + 1

        # ---- drift event record -----------------------------------------------------------------
        if drifted:
            self.events.append(dict(
                n=len(self.events) + 1, step=self.steps, type=dtype,
                pre=(tx0, ty0, HNAME[tk0]), post=(self.tx, self.ty, HNAME[true_head]), exp=exp_pos,
                dv=drift_vec, dr=d_rot * 90, corr=(csx, csy, cdk * 90),
                eb=err_before, ea=err_after, hb=head_before * 90, ha=head_after * 90,
                epos=(self.ex, self.ey), corrected=corrected))

        # ---- log ---------------------------------------------------------------------------------
        rows = ["rank shift(sx,sy) turn match overlap penalty  final"]
        for r, c in enumerate(cands[:5]):
            rows.append(f"{r + 1:>4} ({c[2]:>2},{c[3]:>2})     {c[4] * 90:>3}d  {c[1]:>5} {c[5]:>7} {c[6]:>7.2f} {c[0]:>7.2f}")
        rows.append(f" s=0 ( 0, 0)       0d  {s0:>5} {n0:>7}    0.00 {s0:>7.2f}  <- bina correction (baseline)")
        tbl = "\n   ".join(rows)
        if not drifted:
            dtxt = "no drift"
        else:
            dtxt = (f"{dtype.upper()} DRIFT  added: position=({drift_vec[0]:+d},{drift_vec[1]:+d}) cells, "
                    f"heading={d_rot * 90:+d}deg  [robot ko pata nahi]")
        self.log_text = (
            f"Step {self.steps}  mode={mode}" + (f"  target={target}" if target else "") + "\n"
            f"1 Command u={u} heading={HNAME[cmd]}\n"
            f"2 TRUE motion: {dtxt}\n"
            f"   true ({tx0},{ty0},{HNAME[tk0]}) -> ({self.tx},{self.ty},{HNAME[true_head]})   expected without drift: {exp_pos}\n"
            f"3 Predict est = ({px},{py},{HNAME[pk]})  ->  ERROR before correction: dx={dxb:+d} dy={dyb:+d}  |e|={err_before:.2f} cells, heading={head_before * 90}deg\n"
            f"4 Observe {side}x{side} scan (perception panel me)   overlap with map: {n0}/{side * side} cells\n"
            f"5 Match table (search R={R_used}{' [widened]' if R_used != R else ''}, 4 rotations):\n   {tbl}\n"
            f"6 Correct: ESTIMATED error = shift({csx:+d},{csy:+d}) turn {cdk * 90}deg -> est ({self.ex},{self.ey},{HNAME[self.ek]})\n"
            f"   RESIDUAL error: dx={dxa:+d} dy={dya:+d} |e|={err_after:.2f} cells, heading={head_after * 90}deg\n"
            f"7 Map update: {nwr} cells written; wrong cells={self.wrong_cells()}   uncertainty sigma={self.sigma:.2f} (limit {lim:.1f})"
            f"{'  -> RELOCALIZING' if self.reloc else ''}")
        return True

    def error_stats(self):
        e = np.array(self.hist_after, dtype=float)
        lim = max(0.5, float(self.err_limit))
        return dict(mean=float(e.mean()), rms=float(np.sqrt((e ** 2).mean())), mx=float(e.max()),
                    within=float((e <= lim).mean() * 100.0))

    # -- metrics -----------------------------------------------------------------------
    def metrics(self):
        """Estimated map ko TRUE world (ground truth) se cell-by-cell compare karta hai."""
        N = self.N
        truth = np.where(self.world > 0, 2, 1)
        known = self.map > 0
        nk = int(known.sum())
        correct = int((known & (self.map == truth)).sum())
        return dict(
            cells=N * N, nk=nk, correct=correct, wrong=nk - correct,
            false_obs=int((known & (self.map == 2) & (truth == 1)).sum()),
            missed_obs=int((known & (self.map == 1) & (truth == 2)).sum()),
            obs_ok=int((known & (self.map == 2) & (truth == 2)).sum()), tot_obs=int((truth == 2).sum()),
            acc_known=100.0 * correct / nk if nk else 100.0,
            acc_total=100.0 * correct / (N * N), cov=100.0 * nk / (N * N))

    def record_acc(self):
        m = self.metrics()
        self.hist_acc.append(m["acc_known"])
        self.hist_cov.append(m["cov"])

    def known_pct(self):
        return 100.0 * np.count_nonzero(self.map) / (self.N * self.N)

    def wrong_mask(self):
        truth = np.where(self.world > 0, 2, 1)
        return (self.map > 0) & (self.map != truth)

    def wrong_cells(self):
        return int(self.wrong_mask().sum())


# ----------------------------------------------------------------------
class CellTexts:
    def __init__(self, ax):
        self.ax, self.n, self.t = ax, 0, None

    def ensure(self, N):
        if self.n == N and (self.t is not None or N > TEXT_MAX):
            return
        if self.t is not None:
            for row in self.t:
                for x in row:
                    x.remove()
        self.t = None
        if N <= TEXT_MAX:
            fs = max(4, min(9, 170 / N))
            self.t = [[self.ax.text(x, y, "", ha="center", va="center", fontsize=fs) for x in range(N)]
                      for y in range(N)]
        self.n = N

    def update(self, labels, colors):
        if self.t is None:
            return
        for y, row in enumerate(self.t):
            for x, tx in enumerate(row):
                tx.set_text(labels[y][x])
                tx.set_color(colors[y][x])


PAL = np.array([[0.55, 0.57, 0.61], [1, 1, 1], [0.07, 0.07, 0.07]])


EV_STY = {"position": ("X", "red"), "orientation": ("D", "purple"), "both": ("*", "darkorange")}


def main(autotest=0, save_to=None):
    sim = SlamSim()
    state = {"running": False}

    fig = plt.figure(figsize=(17, 9.8))
    ax_t = fig.add_axes([0.215, 0.44, 0.23, 0.49])
    ax_e = fig.add_axes([0.455, 0.44, 0.23, 0.49])
    ax_s = fig.add_axes([0.70, 0.79, 0.11, 0.14])
    ax_pp = fig.add_axes([0.70, 0.62, 0.11, 0.14])
    ax_pc = fig.add_axes([0.70, 0.45, 0.11, 0.14])
    ax_log = fig.add_axes([0.215, 0.01, 0.42, 0.36])
    ax_err = fig.add_axes([0.665, 0.23, 0.135, 0.13])
    ax_acc = fig.add_axes([0.665, 0.05, 0.135, 0.13])
    ax_st = fig.add_axes([0.815, 0.01, 0.18, 0.95])
    ax_log.axis("off"); ax_st.axis("off")
    log_txt = ax_log.text(0, 1, sim.log_text, va="top", ha="left", fontsize=6.5, family="monospace",
                          transform=ax_log.transAxes)
    st_txt = ax_st.text(0, 1, "", va="top", ha="left", fontsize=6.5, family="monospace", transform=ax_st.transAxes)
    fig.text(0.215, 0.405, "TRUE panel: green = true robot. Markers = jahan DRIFT aaya: red X = position, purple diamond = orientation, "
             "orange star = both (number = drift #).", fontsize=6.5)
    fig.text(0.215, 0.39, "ESTIMATED panel: blue = est robot, green ring = true robot, magenta arrow = POSE CORRECTION (predicted -> corrected), "
             "red/orange cells = galat map cells.", fontsize=6.5)

    img_t = ax_t.imshow(np.ones((sim.N, sim.N, 3)), interpolation="nearest")
    img_e = ax_e.imshow(np.ones((sim.N, sim.N, 3)), interpolation="nearest")
    line_tt, = ax_t.plot([], [], "-", color="green", lw=1)
    line_te, = ax_e.plot([], [], "--", color="green", lw=0.8, alpha=0.6)
    line_ee, = ax_e.plot([], [], "-", color="blue", lw=1)
    dot_t, = ax_t.plot([], [], "o", color="green", ms=6)
    dot_e, = ax_e.plot([], [], "s", color="blue", ms=6)
    dot_g, = ax_e.plot([], [], "o", mfc="none", mec="green", ms=9)
    dot_p, = ax_e.plot([], [], "o", mfc="none", mec="magenta", ms=8, mew=1.5)
    qk = dict(angles="xy", scale_units="xy", scale=1, width=0.012, headwidth=3.5, pivot="tail", zorder=5)
    q_t = ax_t.quiver([0], [0], [1], [0], color="green", **qk)
    q_e = ax_e.quiver([0], [0], [1], [0], color="blue", **qk)
    q_g = ax_e.quiver([0], [0], [1], [0], color="green", alpha=0.5, **qk)
    q_c = ax_e.quiver([0], [0], [0], [0], color="magenta", **dict(qk, width=0.02, zorder=7))
    mk_t = {k: ax_t.plot([], [], ls="", marker=m, color=c, ms=9, mec="k", mew=0.6, zorder=6)[0] for k, (m, c) in EV_STY.items()}
    mk_e = {k: ax_e.plot([], [], ls="", marker=m, color=c, ms=9, mec="k", mew=0.6, zorder=6)[0] for k, (m, c) in EV_STY.items()}
    ev_texts = []
    fov_t = plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor="green", lw=1.2)
    fov_e = plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor="blue", lw=1.2)
    ax_t.add_patch(fov_t)
    ax_e.add_patch(fov_e)
    txt_t, txt_e = CellTexts(ax_t), CellTexts(ax_e)

    def draw_patch(ax, arr, title):
        ax.clear()
        ax.imshow(PAL[arr], interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=6.5)
        side = arr.shape[0]
        vm = {0: sim.val_unexplored, 1: sim.val_free, 2: sim.val_obstacle}
        if side <= 15:
            c = side // 2
            for j in range(side):
                for i in range(side):
                    if i == c and j == c:
                        ax.text(i, j, sim.val_robot, ha="center", va="center", color="red", fontsize=8, weight="bold")
                    else:
                        v = int(arr[j, i])
                        ax.text(i, j, vm[v], ha="center", va="center", fontsize=6,
                                color="white" if v == 2 else "black")

    def stats_text():
        m, es, st = sim.metrics(), sim.error_stats(), max(1, sim.steps)
        lim = max(0.5, float(sim.err_limit))
        perr = float(np.hypot(sim.tx - sim.ex, sim.ty - sim.ey))
        herr = hdiff(sim.tk, sim.ek) * 90
        L = ["== MAP ACCURACY (est map vs TRUE world) ==",
             f"correct known cells: {m['correct']}/{m['nk']} = {m['acc_known']:.1f}%",
             f"overall (all {m['cells']} cells): {m['acc_total']:.1f}%",
             f"coverage (cells known): {m['cov']:.1f}%",
             f"WRONG cells: {m['wrong']} (false obst {m['false_obs']}, missed obst {m['missed_obs']})",
             f"true obstacles found: {m['obs_ok']}/{m['tot_obs']}",
             "",
             "== POSE ERROR (est vs true) ==",
             f"now: {perr:.2f} cells, {herr} deg   (limit {lim:.1f})",
             f"mean/rms/max: {es['mean']:.2f} / {es['rms']:.2f} / {es['mx']:.2f} cells",
             f"steps with error <= limit: {es['within']:.0f}%",
             f"robot uncertainty sigma: {sim.sigma:.2f}" + ("  RELOCALIZING" if sim.reloc else "  (ok)"),
             f"relocalize steps so far: {sim.n_reloc_steps}",
             "",
             "== DRIFT (added; robot ko pata nahi) ==",
             f"events: {sim.n_drifts} in {sim.steps} steps = {100.0 * sim.n_drifts / st:.1f}% of steps"]
        if sim.n_drifts:
            L.append(f"about 1 drift every {sim.steps / sim.n_drifts:.1f} steps; last at step {sim.last_drift_step}")
        L += [f"position {sim.n_by_type['position']} | orientation {sim.n_by_type['orientation']} | both {sim.n_by_type['both']}",
              f"cumulative added: {sim.cum_drift_cells} cells, {sim.cum_drift_rot * 90} deg",
              "",
              "== POSE CORRECTION ==",
              f"applied {sim.n_corr} times / {sim.steps} steps",
              f"helped {sim.n_helped}, hurt {sim.n_hurt}, neutral {sim.n_corr - sim.n_helped - sim.n_hurt}",
              f"total corrected: {sim.cum_corr_cells} cells, {sim.cum_corr_rot * 90} deg"]
        lc = sim.last_corr
        L.append(f"last: shift({lc[0]:+d},{lc[1]:+d}) turn {lc[2]}deg" if lc[3] else "last: no correction needed / not trusted")
        L += ["", "== LAST DRIFT EVENTS ==", " #  step type   drift(dx,dy) dTh  at    err b>a"]
        for ev in sim.events[-9:]:
            L.append(f"{ev['n']:>3} {ev['step']:>4} {ev['type'][:4]:<4} ({ev['dv'][0]:+d},{ev['dv'][1]:+d}) {ev['dr']:>+4d}d "
                     f"({ev['post'][0]},{ev['post'][1]}) {ev['eb']:.1f}>{ev['ea']:.1f}")
        if not sim.events:
            L.append("(abhi tak koi drift nahi)")
        L += ["", "dx,dy = position drift (cells), dTh = heading drift.",
              "err b>a = pose error before > after correction."]
        return "\n".join(L)

    def render():
        N, h = sim.N, sim.half()
        rgb_t = np.ones((N, N, 3))
        rgb_t[sim.world > 0] = 0.07
        img_t.set_data(rgb_t)
        rgb_e = PAL[sim.map]
        wm = sim.wrong_mask()
        rgb_e[wm & (sim.map == 2)] = (0.95, 0.30, 0.30)
        rgb_e[wm & (sim.map == 1)] = (1.0, 0.70, 0.35)
        img_e.set_data(rgb_e)
        for a, im in ((ax_t, img_t), (ax_e, img_e)):
            im.set_extent((-0.5, N - 0.5, N - 0.5, -0.5))
            a.set_xlim(-0.5, N - 0.5); a.set_ylim(N - 0.5, -0.5)
            if N <= 60:
                a.set_xticks(np.arange(-0.5, N, 1), minor=True)
                a.set_yticks(np.arange(-0.5, N, 1), minor=True)
                a.grid(which="minor", color="0.75", lw=0.4)
            else:
                a.grid(False, which="minor")
            a.set_xticks([]); a.set_yticks([])
        txt_t.ensure(N); txt_e.ensure(N)
        if N <= TEXT_MAX:
            lt = [[sim.val_obstacle if sim.world[y, x] else sim.val_free for x in range(N)] for y in range(N)]
            ct = [["white" if sim.world[y, x] else "black" for x in range(N)] for y in range(N)]
            lt[sim.ty][sim.tx] = sim.val_robot; ct[sim.ty][sim.tx] = "red"
            vm = {0: sim.val_unexplored, 1: sim.val_free, 2: sim.val_obstacle}
            le = [[vm[int(sim.map[y, x])] for x in range(N)] for y in range(N)]
            ce = [["white" if sim.map[y, x] == 2 else "black" for x in range(N)] for y in range(N)]
            le[sim.ey][sim.ex] = sim.val_robot; ce[sim.ey][sim.ex] = "red"
            txt_t.update(lt, ct); txt_e.update(le, ce)
        line_tt.set_data([p[0] for p in sim.pathT], [p[1] for p in sim.pathT])
        line_te.set_data([p[0] for p in sim.pathT], [p[1] for p in sim.pathT])
        line_ee.set_data([p[0] for p in sim.pathE], [p[1] for p in sim.pathE])
        dot_t.set_data([sim.tx], [sim.ty]); dot_e.set_data([sim.ex], [sim.ey]); dot_g.set_data([sim.tx], [sim.ty])
        dt, de = DIRS[sim.tk], DIRS[sim.ek]
        q_t.set_offsets([[sim.tx, sim.ty]]); q_t.set_UVC([0.8 * dt[0]], [0.8 * dt[1]])
        q_g.set_offsets([[sim.tx, sim.ty]]); q_g.set_UVC([0.8 * dt[0]], [0.8 * dt[1]])
        q_e.set_offsets([[sim.ex, sim.ey]]); q_e.set_UVC([0.8 * de[0]], [0.8 * de[1]])
        for r, (cx, cy) in ((fov_t, (sim.tx, sim.ty)), (fov_e, (sim.ex, sim.ey))):
            r.set_xy((cx - h - 0.5, cy - h - 0.5)); r.set_width(2 * h + 1); r.set_height(2 * h + 1)

        # pose correction arrow: predicted -> corrected
        lp, lc = sim.last_pred, sim.last_corr
        if lp and lc[3]:
            dot_p.set_data([lp[0]], [lp[1]])
            q_c.set_offsets([[lp[0], lp[1]]]); q_c.set_UVC([lc[0]], [lc[1]]); q_c.set_visible(True)
        else:
            dot_p.set_data([], []); q_c.set_visible(False)

        # drift markers (kahan aaya) + numbers
        for k in EV_STY:
            evs = [e for e in sim.events if e["type"] == k]
            mk_t[k].set_data([e["post"][0] for e in evs], [e["post"][1] for e in evs])
            mk_e[k].set_data([e["epos"][0] for e in evs], [e["epos"][1] for e in evs])
        for tx in ev_texts:
            tx.remove()
        ev_texts.clear()
        for e in sim.events[-8:]:
            ev_texts.append(ax_t.text(e["post"][0] + 0.35, e["post"][1] - 0.35, str(e["n"]), color="red", fontsize=7,
                                      weight="bold", zorder=8))
            ev_texts.append(ax_e.text(e["epos"][0] + 0.35, e["epos"][1] - 0.35, str(e["n"]), color="red", fontsize=7,
                                      weight="bold", zorder=8))

        m = sim.metrics()
        perr = float(np.hypot(sim.tx - sim.ex, sim.ty - sim.ey))
        herr = hdiff(sim.tk, sim.ek) * 90
        ax_t.set_title(f"TRUE world {N}x{N} (seed {sim.used_seed})\ntrue pose=({sim.tx},{sim.ty},{HNAME[sim.tk]})  "
                       f"obstacles={100 * np.count_nonzero(sim.world) / N ** 2:.1f}%  drifts so far={sim.n_drifts}", fontsize=8)
        corr_txt = (f"last correction: shift({lc[0]:+d},{lc[1]:+d}) turn {lc[2]}deg" if lc[3] else "last correction: none")
        ax_e.set_title(f"ESTIMATED map  accuracy={m['acc_known']:.1f}%  coverage={m['cov']:.1f}%  wrong={m['wrong']}\n"
                       f"est=({sim.ex},{sim.ey},{HNAME[sim.ek]}) step {sim.steps}  pose err={perr:.2f}c / {herr}deg\n{corr_txt}",
                       fontsize=8)

        draw_patch(ax_s, sim.last_z, "Perception scan (robot frame)")
        draw_patch(ax_pp, sim.patch_pred, "Stored map @ PREDICTED pose")
        draw_patch(ax_pc, sim.patch_corr, "Stored map @ CORRECTED pose")

        # error plot
        ax_err.clear()
        xs = np.arange(len(sim.hist_after))
        ax_err.plot(sim.hist_before, color="red", lw=0.7, label="err before corr")
        ax_err.plot(sim.hist_after, color="blue", lw=1.2, label="err after corr")
        ax_err.plot(sim.hist_sigma, color="gray", lw=0.8, ls="--", label="sigma")
        ax_err.axhline(max(0.5, float(sim.err_limit)), color="green", lw=0.8, ls=":", label="limit")
        ax_err.plot([e["step"] for e in sim.events], [0] * len(sim.events), "|", color="red", ms=8, label="drift")
        ax_err.set_title("Pose error (cells) per step", fontsize=7)
        ax_err.tick_params(labelsize=6)
        ax_err.legend(fontsize=5, loc="upper left", ncol=2)
        # accuracy plot
        ax_acc.clear()
        ax_acc.plot(sim.hist_acc, color="green", lw=1.2, label="map accuracy % (known)")
        ax_acc.plot(sim.hist_cov, color="black", lw=0.8, ls="--", label="coverage %")
        ax_acc.plot([e["step"] for e in sim.events], [0] * len(sim.events), "|", color="red", ms=8)
        ax_acc.set_ylim(-3, 103)
        ax_acc.set_title("Map accuracy & coverage (%)", fontsize=7)
        ax_acc.tick_params(labelsize=6)
        ax_acc.legend(fontsize=5, loc="lower right")
        log_txt.set_text(sim.log_text)
        st_txt.set_text(stats_text())
        fig.canvas.draw_idle()

    # ---- controls -------------------------------------------------------------
    cur = {"y": 0.965}

    def title(t):
        fig.text(0.01, cur["y"], t, fontsize=8.5, weight="bold")
        cur["y"] -= 0.03

    def tb(label, init):
        ax = fig.add_axes([0.105, cur["y"] - 0.005, 0.085, 0.024])
        cur["y"] -= 0.031
        return TextBox(ax, label, initial=str(init), label_pad=0.9)

    title("World (seed -1 = random)")
    tb_n = tb("Grid N", sim.N)
    tb_op = tb("Obst %", sim.obstacle_pct)
    tb_seed = tb("Seed", sim.seed)
    title("Drift/error (Type: r/p/o/b)")
    tb_fov = tb("FOV odd", sim.fov)
    tb_drift = tb("Drift %", sim.drift_pct)
    tb_dtype = tb("Type", "random")
    tb_slip = tb("Slip max", sim.max_slip)
    tb_rot = tb("Rot max", sim.max_rot)
    tb_lim = tb("Err limit", sim.err_limit)
    title("Scan matching (live)")
    tb_R = tb("Search R", sim.search_R)
    tb_pen = tb("Shift pen", sim.penalty)
    tb_rpen = tb("Rot pen", sim.rot_penalty)
    tb_mg = tb("Margin", sim.margin)
    title("Cell values (live)")
    tb_vu = tb("Unexpl.", sim.val_unexplored)
    tb_vf = tb("Free", sim.val_free)
    tb_vo = tb("Obstacle", sim.val_obstacle)
    tb_vr = tb("Robot", sim.val_robot)
    title("Simulation")
    tb_jump = tb("Jump N", 10)
    tb_ms = tb("Speed ms", 200)

    def button(x, w, label):
        return Button(fig.add_axes([x, cur["y"] - 0.005, w, 0.028]), label)

    btn_gen = button(0.01, 0.18, "Generate new world"); cur["y"] -= 0.034
    btn_reset = button(0.01, 0.18, "Reset pose only"); cur["y"] -= 0.034
    btn_step = button(0.01, 0.087, "Step")
    btn_jump = button(0.103, 0.087, "Run N"); cur["y"] -= 0.034
    btn_run = button(0.01, 0.18, "Run / Pause (live)"); cur["y"] -= 0.034
    btn_force = button(0.01, 0.18, "Force drift (next step)")

    def sync():
        def f(t, d):
            try:
                return float(t.text)
            except Exception:
                return d
        sim.N = int(max(10, min(1000, f(tb_n, sim.N))))
        sim.obstacle_pct = max(0, min(60, f(tb_op, sim.obstacle_pct)))
        sim.seed = int(f(tb_seed, sim.seed))
        sim.fov = int(f(tb_fov, sim.fov))
        sim.drift_pct = max(0, min(100, f(tb_drift, sim.drift_pct)))
        c = tb_dtype.text.strip().lower()[:1]
        sim.drift_mode = {"p": "position", "o": "orientation", "b": "both"}.get(c, "random")
        sim.max_slip = int(max(1, min(5, f(tb_slip, sim.max_slip))))
        sim.max_rot = int(max(1, min(2, f(tb_rot, sim.max_rot))))
        sim.err_limit = max(0.5, min(20, f(tb_lim, sim.err_limit)))
        sim.search_R = int(max(0, min(10, f(tb_R, sim.search_R))))
        sim.penalty = max(0, min(2, f(tb_pen, sim.penalty)))
        sim.rot_penalty = max(0, min(3, f(tb_rpen, sim.rot_penalty)))
        sim.margin = max(0, min(5, f(tb_mg, sim.margin)))
        sim.val_unexplored, sim.val_free = tb_vu.text, tb_vf.text
        sim.val_obstacle, sim.val_robot = tb_vo.text, tb_vr.text
        try:
            timer.interval = int(max(20, f(tb_ms, 200)))
        except Exception:
            pass

    def on_gen(_):
        state["running"] = False; sync(); sim.generate_world(); render()

    def on_reset(_):
        state["running"] = False; sync(); sim.place_robot(); render()

    def on_step(_):
        state["running"] = False; sync(); sim.step(); render()

    def on_jump(_):
        state["running"] = False; sync()
        for _i in range(max(1, int(float(tb_jump.text)))):
            if not sim.step():
                break
        render()

    def on_run(_):
        state["running"] = not state["running"]

    def on_force(_):
        sim.force_next = True

    btn_gen.on_clicked(on_gen); btn_reset.on_clicked(on_reset); btn_step.on_clicked(on_step)
    btn_jump.on_clicked(on_jump); btn_run.on_clicked(on_run); btn_force.on_clicked(on_force)

    def on_timer():
        if state["running"]:
            sync()
            ok = sim.step()
            render()
            if not ok:
                state["running"] = False

    timer = fig.canvas.new_timer(interval=200)
    timer.add_callback(on_timer)
    timer.start()

    render()
    if autotest:
        for _ in range(autotest):
            if not sim.step():
                break
            render()
        if save_to:
            fig.savefig(save_to, dpi=80)
        return sim
    plt.show()


if __name__ == "__main__":
    main()
