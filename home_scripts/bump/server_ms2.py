"""Closed-loop server for the multi-stage diffusion: state in, the next piece of motion out.

request : start (53,), goal (2,), thr, act0, ball (2,) (where the ball is, or will stop)
reply   : plan (T, 53) at 10 Hz up to the settled moment after the NEXT touch (a tap), or to the end (a kick);
          act 1 dribble / 2 kick = what the diffusion decided; votes = share of its candidates that agree

The action is the diffusion's: every candidate says which action its next touch belongs to, the majority decides, and
the best candidate of that action is executed: its ball goes toward the goal without a jump, and the robot comes from
behind the ball without walking over it first.

Every plan starts with the action "walk" (act0 of the request is only used with --tell-action). In the data a dribble
label between taps means "already lined up behind the ball"; a real tap often ends elsewhere, and the plans then walk
over the ball (12D 40k: 7% good candidates after a bad tap, 26% when told "walk"). Walk is known from every angle and
leads to taps as well as kicks, so it also gives no hint about the decision.

Two planners (README "Merged or stage switch"):
  merged        one diffusion does everything (default)
  stage switch  --kick-run: the diffusion above walks, dribbles and decides when to kick; the kick itself is planned by a
                second diffusion trained on walk + kick only. --switch rule: kick when the ball is within thr of the goal
                instead of asking the diffusion (baseline for the decision).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from multiprocessing.connection import Listener

import numpy as np

ROOT = os.environ["G1_4D_ROOT"]
sys.path[:0] = [ROOT, os.path.join(ROOT, "comp_diffuser_release")]
import diffuser.utils.config as _c  # noqa: E402
_call = _c.Config.__call__
_c.Config.__call__ = lambda s, *a, **k: (vars(s).pop("savepath", None), _call(s, *a, **k))[1]       # no write into the run folder
from g1_4d.expander import Expander  # noqa: E402
from g1_4d.features import touch_steps  # noqa: E402
from g1_4d.planner4d_server import Planner4D, pack, torch, unpack  # noqa: E402
from g1_4d.kick_smooth import through_ball, tidy_ball  # noqa: E402
from g1_4d.planner_ms import MultiStagePlanner  # noqa: E402
from g1_4d.planner_ms_desc import ACT, BALL, KICK, PEL  # noqa: E402
from g1_4d.se2 import _rot, pose_T, to_frame  # noqa: E402


def _templates_kick_only(self, path, _orig=MultiStagePlanner._end_templates):
    """A model trained on walk + kick only has no dribble episodes: end state and length come from the kicks alone."""
    from diffuser.datasets.ogb_dset.g1_soccer_dset import planner_file
    with np.load(planner_file(path)) as d:
        if (d["ep_source"] != "kick").any():
            return _orig(self, path)
        O, L, G, true_len = d["observations"], d["ep_length"], d["ep_goal"], d["ep_length_true"]
    st, rows = np.r_[0, np.cumsum(L)[:-1]], []
    for i in range(len(L)):
        x0, x1 = O[st[i]], O[st[i] + L[i] - 1]
        a, ref = np.arctan2(*(G[i, :2] - x0[11:13])[::-1]), x0[11:13]
        rows.append(np.r_[_rot(x1[:2] - ref, -a), _rot(x1[11:13] - ref, -a), _rot(x1[3:5], -a), x1[55:58]])
    self.ends, self.len_fit, self.kick_s = {"kick": np.median(rows, 0)}, np.zeros(2), float(np.median(true_len / 50))


MultiStagePlanner._end_templates = _templates_kick_only


def cut_point(x, t, t_next, tap):
    """Where to stop executing: after a tap the calmest pelvis moment before the next touch; after a kick 3 s later."""
    n = len(x)
    if not tap:
        return min(n, t + 31)
    a, b = t + 8, min(n - 2, (t_next - 5) if t_next > 0 else t + 35)
    if b <= a:
        return min(n, a + 1)
    v = np.linalg.norm(np.diff(x[:, PEL], axis=0), axis=1)
    v = np.convolve(v, np.ones(3) / 3, "same") + 0.3 * np.linalg.norm(np.diff(x[:, BALL], axis=0), axis=1)
    return a + int(np.argmin(v[a:b])) + 1


TAP_STANCE = np.array([0.28, -0.095])     # the ball in the recorded taps, 0.3 s before the touch until the touch: metres
#                                           ahead (2..98%: 0.16..0.35) and to the left (-0.17..-0.02) of the pelvis; the
#                                           robot faces the goal within 4 deg


KICK_BOX = np.array([[0.08, 0.24], [0.06, 0.19]])   # pelvis at the kick: metres behind the ball (seen from the goal) and to its
#                                           left. 1,700 simulated kicks: 79% strict from about here, 57% from elsewhere (weak_kicks.py)


class ClosedLoop:
    clear = 0.0
    strong, stance, check_path, kick_stance = 0.0, True, True, False         # defaults for tools that only use rate() (diag_overfit.py)

    def __init__(self, run_dir, mlp, epoch, n_samples, tell_action=False, check_path=True, tries=3, stance=True, snap=False,
                 kicker=None, switch="diffusion", strong=0.0, kick_stance=False, smooth_kick="", free_ball=False):
        self.free_ball = bool(free_ball)             # plan without holding the ball still, put it in place afterwards
        self.smooth_kick = tuple(int(v) for v in smooth_kick.split(":")) if smooth_kick else ()
        self.kick_stance = bool(kick_stance)
        self.tries, self.stance, self.snap = tries, stance, snap
        self.kicker, self.switch, self.strong = kicker, switch, float(strong)
        self.tell_action, self.check_path = tell_action, check_path
        self.pl = MultiStagePlanner(run_dir, epoch, n_samples=n_samples)
        self.pl.pin_ball = self.pl.pin_ball and not self.free_ball
        self.ex = Expander(mlp, contact_mode="plan")
        assert self.ex.cfg.marker_at == "touches" and self.ex.cfg.plan_dim == 4 + self.pl.h, \
            f"needs a multi-touch MLP for {4 + self.pl.h}D plans"

    def rate(self, x, ball, g, head=None):
        """(score, action of the first touch, its step, where to stop): lower is better, >= 200 = something is wrong."""
        ts = touch_steps(x[:, BALL], x[:, PEL])
        if not ts:
            return 1000.0, -1, -1, 0
        t, tn = ts[0], ts[1] if len(ts) > 1 else -1
        act = int(x[min(len(x) - 1, t + 1), ACT].argmax())
        end = cut_point(x, t, tn, act != KICK)
        v = x[end - 1, BALL] - x[max(0, t - 1), BALL]
        ang = np.degrees(abs(np.arctan2(v[0] * g[1] - v[1] * g[0], v @ g))) if np.linalg.norm(v) > 0.05 else 180.0
        hop = np.linalg.norm(np.diff(x[:t + 2, BALL], axis=0), axis=1).max()
        reach = np.linalg.norm(x[t, PEL] - x[max(0, t - 1), BALL])
        bad = float(hop > 0.4 or reach > (0.75 if act == KICK else 0.6))
        if self.check_path:
            drift = np.linalg.norm(x[:max(1, t - 1), BALL] - ball, axis=1).max()     # the ball must wait for the robot,
            bad += 3.0 * (drift > 0.3)                                               # else the decoder refuses the plan
            if act != KICK and self.strong:          # planned ball movement in the first 0.5 s: below 0.45 m half the taps
                push = float((x[min(len(x) - 1, t + 5), BALL] - x[max(0, t - 1), BALL]) @ g) / max(float(np.linalg.norm(g)), 1e-6)
                bad += 0.15 * (push < self.strong)                     # fail, above 0.6 m one in six (weak_taps.py)
            if act != KICK:                          # recorded taps: 0.22+ m until the touch, then 0.17-0.30 m behind;
                near = np.linalg.norm(x[:max(1, t - 1), PEL] - ball, axis=1).min()   # recorded kicks come from any side
                behind = float((ball - x[t, PEL]) @ g) / max(float(np.linalg.norm(g)), 1e-6)
                bad += 0.5 * (near < 0.2) + 0.5 * (behind < 0.1)
                if self.stance:                      # how far the plan is from the recorded stance (10 cm = 30 points)
                    u = g / max(float(np.linalg.norm(g)), 1e-6)
                    k = np.arange(max(0, t - 3), t + 1)
                    r = ball - x[k, PEL]
                    off = np.abs(np.c_[r @ u, r @ np.array([-u[1], u[0]])] - TAP_STANCE)
                    ang = 0.3 * ang + 300.0 * float(np.linalg.norm(np.maximum(off - 0.02, 0.0), axis=1).mean())
                    if head is not None:
                        c = float(np.clip((head[k] @ u).mean(), -1.0, 1.0))
                        ang += 0.5 * np.degrees(np.arccos(c))
            if act == KICK and self.kick_stance:     # 10 cm outside the box = 30 points; the direction counts less, as for taps
                u = g / max(float(np.linalg.norm(g)), 1e-6)
                r = x[t, PEL] - ball
                r = np.array([-r @ u, r @ np.array([-u[1], u[0]])])
                ang = 0.3 * ang + 300.0 * float(np.linalg.norm(np.maximum(np.maximum(KICK_BOX[:, 0] - r, r - KICK_BOX[:, 1]), 0.0)))
        if self.clear:                               # room between robot and ball until 1 s before the touch; 10 cm short = 30 points
            near = np.linalg.norm(x[:max(1, t - 10), PEL] - ball, axis=1)
            ang += 300.0 * max(0.0, min(self.clear, float(near[0])) - float(near.min()))
        return ang + 400.0 * bad, act, t, end

    def kick_plan(self, start53, goal, thr, ball, info, votes):
        """The kick from the walk + kick specialist (Planner4D), in the same reply format."""
        s = np.asarray(start53, np.float32).copy()
        s[11:13], s[14:16] = ball, 0.0
        T = pose_T(s)                                             # its training data: robot at (0, 0) facing +x
        loc = to_frame(s, T).astype(np.float32)
        to_goal = _rot(np.asarray(goal, np.float64)[:2] - T[1], -T[0])
        x53, inf = self.kicker.plan(loc, np.r_[to_goal, s[13]].astype(np.float32))
        x53 = to_frame(np.asarray(x53, np.float32), T, inverse=True)
        x4 = np.asarray(inf["plan4d"], np.float32)[:, :4]
        x4 = np.c_[_rot(x4[:, :2], T[0]) + T[1], _rot(x4[:, 2:4], T[0]) + T[1]].astype(np.float32)
        ts = touch_steps(x4[:, 2:4], x4[:, :2])
        t = ts[0] if ts else len(x4) - 1
        end = cut_point(x4, t, -1, False)
        x10 = np.zeros((end, 10), np.float32)
        x10[:, :4], x10[:, 4:6], x10[:, 6] = x4[:end], np.asarray(goal, np.float32)[:2], thr
        x10[np.arange(end), np.where(np.arange(end) < t - 5, 7, 7 + KICK)] = 1.0
        full = np.zeros((len(x4), 10), np.float32)                # the whole path, for the video
        full[:, :4], full[:, 4:6], full[:, 6] = x4, np.asarray(goal, np.float32)[:2], thr
        full[np.arange(len(x4)), np.where(np.arange(len(x4)) < t - 5, 7, 7 + KICK)] = 1.0
        return dict(full10=full, skip=0, plan=np.asarray(x53, np.float32)[:end], plan10=x10, act=2, votes=votes, score=float(np.min(inf["scores"])),
                    touch=t, n_comp=inf["n_comp"], dist=info["dist"], by=np.array("kick specialist"))

    def step(self, start53, goal, thr, act0, ball):
        yaw = float(np.arctan2(start53[4], start53[3]))
        ball = np.asarray(ball, np.float64)[:2]
        g = np.asarray(goal, np.float64)[:2] - ball
        rows, cands, head = [], [], []
        for _ in range(self.tries):                  # draw again while every plan has something wrong
            c, info = self.pl.plan10(start53[:2], yaw, ball, goal, thr, act0=int(act0) if self.tell_action else 0)
            if self.free_ball:
                c = np.stack([tidy_ball(x, ball) for x in c]).astype(np.float32)
            cands += list(c)
            head += list(info["heading"]) if info["heading"] is not None else []
            rows += [self.rate(x, ball, g, h) for x, h in
                     zip(c, info["heading"] if info["heading"] is not None else [None] * len(c))]
            acts = np.array([r[1] for r in rows])
            kick = (acts == KICK).sum() * 2 > (acts >= 0).sum()
            if self.switch == "rule":
                kick = info["dist"] <= float(thr)
            if kick and self.kicker is not None:
                return self.kick_plan(start53, goal, thr, ball, info, float(np.mean(acts == KICK)))
            ok = [i for i, r in enumerate(rows) if r[1] >= 0 and (r[1] == KICK) == kick]
            if ok and min(rows[i][0] for i in ok) < 60:
                break
        if not ok:
            raise ValueError("no candidate touches the ball")
        i = min(ok, key=lambda k: rows[k][0])
        score, _, t, end = rows[i]
        x = cands[i][:end].copy()
        if self.snap and not kick:                   # test only: move the approach so that the robot stops at the recorded
            u = g / np.linalg.norm(g)                # stance (the plans are 0.1-0.2 m off, see PROGRESS.md 2026-12-12)
            want = ball - TAP_STANCE[0] * u - TAP_STANCE[1] * np.array([-u[1], u[0]])
            off = want - x[max(0, t - 3):t + 1, PEL].mean(0)
            off *= min(1.0, 0.5 / max(float(np.linalg.norm(off)), 1e-6))
            w = np.clip((np.arange(len(x)) - (t - 30)) / 25.0, 0.0, 1.0)
            if t < 30:
                w = np.clip(np.arange(len(x)) / max(1.0, t - 5.0), 0.0, 1.0)
            x[:, PEL] += (w * w * (3 - 2 * w))[:, None] * off
        if kick and self.smooth_kick:                # the plans stop behind the ball and jump 0.3 m at the touch
            x[:, PEL] = through_ball(x[:, PEL], t, *self.smooth_kick)
        idle = np.flatnonzero(np.linalg.norm(x[:, PEL] - x[0, PEL], axis=1) > 0.05)      # training windows are padded
        k = max(0, (int(idle[0]) if len(idle) else 0) - 5)                                 # with standing: skip the wait
        k = min(k, max(0, t - 12))
        z = x[k:, :4] if not head else np.c_[x[k:, :4], head[i][k:end]]
        plan = self.ex.expand(z, start53)
        return dict(plan=plan, plan10=x[k:], act=2 if kick else 1, votes=float(np.mean((acts == KICK) == kick)),
                    score=score, touch=t - k, n_comp=info["n_comp"], dist=info["dist"],
                    full10=cands[i], skip=k)         # the whole chosen candidate (for render_shadow.py); plan10 = its executed part


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--mlp", default="runs/mlp_taps_aug8/mlp.npz")
    ap.add_argument("--epoch", default="latest")
    ap.add_argument("--n-samples", type=int, default=32)
    ap.add_argument("--tell-action", action="store_true", help="start each plan with the last action instead of 'walk'")
    ap.add_argument("--no-path-check", action="store_true", help="do not mark down plans that walk over the ball")
    ap.add_argument("--snap", action="store_true", help="test only: shift the approach of a tap onto the recorded stance")
    ap.add_argument("--strong", type=float, default=0.0, help="prefer taps planned to move the ball this far (m) in 0.5 s")
    ap.add_argument("--kick-stance", action="store_true", help="prefer kick plans that stand where kicks work in the simulator")
    ap.add_argument("--smooth-kick", default="", help="BEFORE:AFTER steps (10:4): smooth body path through the ball at the kick (kick_smooth.py)")
    ap.add_argument("--free-ball", action="store_true", help="do not hold the ball in the denoising steps (that makes the robot wait and jump at "
                    "the touch); put it in place afterwards (kick_smooth.tidy_ball)")
    ap.add_argument("--no-stance", action="store_true", help="do not score taps by the recorded stance at the ball")
    ap.add_argument("--kick-run", default="", help="stage switch: plan the kick with this walk + kick diffusion (run folder)")
    ap.add_argument("--kick-epoch", default="160000")
    ap.add_argument("--kick-mlp", default="runs/mlp6d_kmt_aug8/mlp.npz")
    ap.add_argument("--switch", choices=("diffusion", "rule"), default="diffusion", help="who decides when to kick")
    ap.add_argument("--clear", type=float, default=0.0, help="prefer plans that keep this distance (m) to the ball while walking around it")
    ap.add_argument("--port", type=int, default=5571)
    a = ap.parse_args()
    torch.manual_seed(0)
    kicker = None
    if a.kick_run:                                                # the settings of the final walk + kick test
        import glob
        rd = sorted(glob.glob(os.path.join(os.path.abspath(a.kick_run), "g1soccer-kick-v0/diffusion/*/")))[0].rstrip("/")
        kicker = Planner4D(rd, os.path.abspath(a.kick_mlp), epoch=a.kick_epoch, n_samples=a.n_samples, contact_mode="plan",
                           pin_reach=0.6, pick_consistent=True)
    cl = ClosedLoop(os.path.abspath(a.run_dir), os.path.abspath(a.mlp), a.epoch, a.n_samples, a.tell_action,
                    not a.no_path_check, stance=not a.no_stance, snap=a.snap, kicker=kicker, switch=a.switch, strong=a.strong,
                    kick_stance=a.kick_stance, smooth_kick=a.smooth_kick, free_ball=a.free_ball)
    cl.clear = a.clear
    with Listener(("127.0.0.1", a.port), backlog=64, authkey=b"g1ms") as ls:
        print(f"[ms_server] ready on {a.port}", flush=True)
        while True:
            with ls.accept() as c:
                try:
                    q = unpack(c.recv_bytes())
                    t0 = time.perf_counter()
                    r = cl.step(np.asarray(q["start"], np.float32), q["goal"], float(q["thr"]), int(q["act0"]), q["ball"])
                    c.send_bytes(pack(**r))
                    print(f"[ms_server] dist {r['dist']:.2f} thr {float(q['thr']):.0f} -> {'kick' if r['act'] == 2 else 'tap'} "
                          f"(votes {r['votes']:.0%}, score {r['score']:.0f}, K {r['n_comp']}) {time.perf_counter() - t0:.1f}s", flush=True)
                except Exception as e:  # noqa: BLE001
                    print(traceback.format_exc(), flush=True)
                    c.send_bytes(pack(error=np.array(f"{type(e).__name__}: {e}")))


if __name__ == "__main__":
    main()
