"""Decide whether the ant kicked the ball or escorted it.

Reads the 42-D MuJoCo rollouts a planning run pickles to `00_rout.pkl` and
classifies every episode as KICK / PUSH / CARRY / NO-CONTACT, independently of
the V7 energy that produced the plan. The energy and `[FINAL TRAJ V7]` share
code, so judging a run by them is partly circular; everything here is measured
on what the robot actually did.

    python comp_diffuser_release/tools/analyze_kick.py <run_dir>

`<run_dir>` is the planner's savepath, i.e. the directory holding `00_rout.pkl`
(and usually `00_rollout.json`), including the `-srNN` renamed form. Pass
`--plot` for a per-episode distance/speed figure.
"""

import argparse
import json
import os
import pickle
import sys

import numpy as np


## layout of the 42-D antsoccer observation, == concat(qpos[22], qvel[20])
ANT_XY = [0, 1]
BALL_XY = [15, 16]
BALL_VEL = [36, 37]


class KickCriteria:
    """Thresholds defining a kick, all in raw MuJoCo units.

    These are deliberately *not* the SOCCER_V7_* guidance knobs. The guidance
    says what to aim for during sampling; this says what counts as a kick when
    grading the result, and the two should be able to disagree.
    """

    def __init__(self, **kw):
        ## ant and ball are touching below this xy distance
        self.contact_dist = 0.60
        ## ant is clear of the ball above this one
        self.separation_dist = 1.00
        ## ball counts as in motion above this speed
        self.moving_speed = 0.30

        ## --- the four conditions ---
        ## C2: peak ball speed after contact
        self.min_ball_speed = 2.00
        ## C3: distance the ball covers while the ant is clear of it
        self.min_free_travel = 1.00
        ## C4: ball progress minus ant progress along the kick direction
        self.min_kick_score = 0.25
        ## a carry is a run where the ant is touching the ball for most of the
        ## time the ball is moving
        self.max_possession_frac = 0.50
        ## A dribble is many small touches. Judging an episode by its single
        ## best release is not enough: over a few thousand steps an ant that
        ## nudges the ball 30 times will produce one good-looking nudge by
        ## chance. So also require that one release did most of the work, and
        ## that there were not many of them.
        self.min_dominant_frac = 0.25
        self.max_contacts = 6

        ## steps after contact over which the kick is measured
        self.kick_window = 30

        for k, v in kw.items():
            if v is not None:
                assert hasattr(self, k), k
                setattr(self, k, type(getattr(self, k))(v))


def _contact_events(in_contact):
    """Contiguous runs of True, as (start, end_inclusive) index pairs."""
    events = []
    start = None
    for t, flag in enumerate(in_contact):
        if flag and start is None:
            start = t
        elif not flag and start is not None:
            events.append((start, t - 1))
            start = None
    if start is not None:
        events.append((start, len(in_contact) - 1))
    return events


def analyze_episode(rollout, crit: KickCriteria):
    """Classify one rollout. `rollout` is np (T, 42) of raw MuJoCo state."""
    rollout = np.asarray(rollout, dtype=np.float64)
    assert rollout.ndim == 2 and rollout.shape[1] == 42, rollout.shape

    ant = rollout[:, ANT_XY]
    ball = rollout[:, BALL_XY]
    ball_v = rollout[:, BALL_VEL]
    n_steps = len(rollout)

    dist = np.linalg.norm(ant - ball, axis=-1)
    speed = np.linalg.norm(ball_v, axis=-1)
    in_contact = dist < crit.contact_dist
    is_clear = dist > crit.separation_dist
    moving = speed > crit.moving_speed

    ## how much of the ball's motion happened with the ant attached to it;
    ## this alone separates a dribble from a strike
    possession_frac = (
        float((moving & in_contact).sum()) / float(moving.sum())
        if moving.any() else float('nan')
    )

    ## per-step ball displacement, used for path lengths
    step_disp = np.zeros(n_steps)
    step_disp[1:] = np.linalg.norm(ball[1:] - ball[:-1], axis=-1)

    ball_path = float(step_disp.sum())
    ant_path = float(np.linalg.norm(ant[1:] - ant[:-1], axis=-1).sum())
    ## distance the ball covered on its own, anywhere in the episode
    free_travel_total = float(step_disp[is_clear].sum())

    out = dict(
        n_steps=n_steps,
        possession_frac=possession_frac,
        ball_path=ball_path,
        ant_path=ant_path,
        free_travel_total=free_travel_total,
        ball_net_disp=float(np.linalg.norm(ball[-1] - ball[0])),
        max_ball_speed=float(speed.max()),
        final_gap=float(dist[-1]),
        min_dist=float(dist.min()),
    )

    events = _contact_events(in_contact)
    if not events:
        out.update(verdict='NO-CONTACT', reasons=['ant never reached the ball'],
                   is_kick=False)
        return out

    ## The interesting contact is the one the ball actually leaves: score every
    ## release by how far the ball then travels untouched, and keep the best.
    ## An event running to the final step has an empty window and scores 0 --
    ## that is the escort signature, not a missing contact, so it still counts.
    best = None
    for (c_start, c_end) in events:
        w_end = min(c_end + 1 + crit.kick_window, n_steps)
        w = slice(c_end + 1, w_end)
        travel = float(step_disp[w][is_clear[w]].sum()) if w_end > c_end + 1 else 0.0
        if best is None or travel > best['free_travel']:
            best = dict(contact_start=c_start, contact_end=c_end,
                        window_end=w_end, free_travel=travel)

    c_end, w_end = best['contact_end'], best['window_end']
    has_window = w_end > c_end + 1
    w = slice(c_end + 1, w_end)

    ## kick direction: where the ball went after being released
    last = w_end - 1 if has_window else c_end
    u_vec = ball[last] - ball[c_end]
    u_n = float(np.linalg.norm(u_vec))
    u = u_vec / u_n if u_n > 1e-8 else np.zeros(2)

    ball_prog = float(np.dot(ball[last] - ball[c_end], u))
    ant_prog = float(np.dot(ant[last] - ant[c_end], u))
    peak_speed = float(speed[w].max()) if has_window else 0.0
    speed_gain = peak_speed - float(speed[c_end])

    ## first step after release at which the ant is clear of the ball
    clear_after = np.nonzero(is_clear[c_end:])[0]
    steps_to_separate = int(clear_after[0]) if len(clear_after) else -1

    ## share of the ball's whole journey delivered by this one release
    dominant_frac = best['free_travel'] / ball_path if ball_path > 1e-8 else 0.0

    out.update(
        contact_t=c_end,
        contact_dist=float(dist[c_end]),
        n_contacts=len(events),
        dominant_frac=dominant_frac,
        free_travel=best['free_travel'],
        ball_progress=ball_prog,
        ant_progress=ant_prog,
        kick_score=ball_prog - ant_prog,
        peak_ball_speed=peak_speed,
        ball_speed_gain=speed_gain,
        steps_to_separate=steps_to_separate,
        max_sep_after=float(dist[w].max()) if has_window else float(dist[c_end]),
        separated=steps_to_separate >= 0,
    )

    ## --- the verdict ---
    checks = {
        'impulse (peak speed)': peak_speed >= crit.min_ball_speed,
        'free travel': best['free_travel'] >= crit.min_free_travel,
        'ball outruns ant': (ball_prog - ant_prog) >= crit.min_kick_score,
        'not a carry': (possession_frac <= crit.max_possession_frac
                        if np.isfinite(possession_frac) else False),
        'one dominant release': dominant_frac >= crit.min_dominant_frac,
        'few contacts': len(events) <= crit.max_contacts,
    }
    failed = [k for k, ok in checks.items() if not ok]

    multi_touch = not (checks['one dominant release'] and checks['few contacts'])

    if not failed:
        verdict = 'KICK'
    elif not checks['not a carry']:
        ## the ant was touching the ball for most of the time it was moving
        verdict = 'CARRY'
    elif multi_touch and ball_path > crit.min_free_travel:
        ## the ball travelled, but as a series of nudges rather than one strike
        verdict = 'DRIBBLE'
    elif checks['impulse (peak speed)'] or best['free_travel'] > 0.1:
        ## a single real release, just not a convincing one
        verdict = 'PUSH'
    else:
        verdict = 'CARRY'

    out.update(verdict=verdict, is_kick=not failed, reasons=failed)
    return out


def find_pkl(path):
    """Locate 00_rout.pkl from a run dir, a parent of several, or the file itself.

    Run directories are timestamped and get renamed with the success rate when
    the episode loop finishes, so pointing at the parent and taking the newest
    is usually what you want.
    """
    if os.path.isfile(path):
        return path

    if not os.path.isdir(path):
        raise SystemExit(f'no such file or directory: {path}')

    direct = os.path.join(path, '00_rout.pkl')
    if os.path.isfile(direct):
        return direct

    found = []
    for root, _dirs, files in os.walk(path):
        if '00_rout.pkl' in files:
            found.append(os.path.join(root, '00_rout.pkl'))

    if not found:
        listing = sorted(os.listdir(path))[:10]
        raise SystemExit(
            f'no 00_rout.pkl under {path}\n'
            f'  that directory contains: {listing or "(empty)"}\n'
            '\n'
            'Point this at a planner savepath -- a timestamped directory like\n'
            '  <logs>/250118-203312-847-nm20-ems5k-ncp5-interleave-evSd0-pkl-st63-sr40\n'
            'or at any parent of one. The "-pkl" in the name means the rollouts\n'
            'were saved; runs made before is_save_pkl was enabled have none, and\n'
            'there is no way to recover them -- those episodes must be re-run.')

    found.sort(key=os.path.getmtime)
    if len(found) > 1:
        print(f'[found {len(found)} runs under {path}, using the newest]')
    return found[-1]


def load_run(path):
    """Return (rollouts, is_suc list or None). Accepts a dir or a .pkl path."""
    pkl_path = find_pkl(path)
    json_path = os.path.join(os.path.dirname(pkl_path), '00_rollout.json')

    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    rollouts = data['ep_rollouts_full']

    is_suc = None
    if os.path.isfile(json_path):
        with open(json_path) as f:
            is_suc = json.load(f).get('ep_is_suc')

    return rollouts, is_suc


def plot_run(rollouts, results, crit, out_path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('[plot] matplotlib not available, skipping')
        return

    n = len(rollouts)
    fig, axes = plt.subplots(n, 1, figsize=(10, 2.6 * n), squeeze=False)
    for i, (rollout, res) in enumerate(zip(rollouts, results)):
        r = np.asarray(rollout)
        dist = np.linalg.norm(r[:, ANT_XY] - r[:, BALL_XY], axis=-1)
        speed = np.linalg.norm(r[:, BALL_VEL], axis=-1)
        ax = axes[i][0]
        ax.plot(dist, label='ant-ball distance', color='tab:blue')
        ax.plot(speed, label='ball speed', color='tab:orange', alpha=0.7)
        ax.axhline(crit.contact_dist, ls=':', c='gray')
        ax.axhline(crit.separation_dist, ls='--', c='gray')
        if 'contact_t' in res:
            ax.axvline(res['contact_t'], c='tab:red', ls='-', alpha=0.6)
        ax.set_title(f"ep{i}  {res['verdict']}  "
                     f"possession={res['possession_frac']:.2f}", fontsize=9)
        ax.set_ylabel('raw units')
        if i == 0:
            ax.legend(fontsize=7, loc='upper right')
    axes[-1][0].set_xlabel('env step')
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    print(f'[plot] wrote {out_path}')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run', help='planner savepath, or a path to 00_rout.pkl')
    p.add_argument('--contact-dist', type=float, dest='contact_dist')
    p.add_argument('--separation-dist', type=float, dest='separation_dist')
    p.add_argument('--min-ball-speed', type=float, dest='min_ball_speed')
    p.add_argument('--min-free-travel', type=float, dest='min_free_travel')
    p.add_argument('--min-kick-score', type=float, dest='min_kick_score')
    p.add_argument('--max-possession-frac', type=float, dest='max_possession_frac')
    p.add_argument('--kick-window', type=int, dest='kick_window')
    p.add_argument('--plot', action='store_true', help='write kick_analysis.png')
    p.add_argument('--json', dest='json_out', help='also write the metrics here')
    args = p.parse_args(argv)

    crit = KickCriteria(**{k: v for k, v in vars(args).items()
                           if k not in ('run', 'plot', 'json_out')})
    pkl_path = find_pkl(args.run)
    run_dir = os.path.dirname(pkl_path)
    rollouts, is_suc = load_run(pkl_path)
    results = [analyze_episode(r, crit) for r in rollouts]

    print(f'\n{len(results)} episodes from {run_dir}')
    print(f'contact<{crit.contact_dist}  separated>{crit.separation_dist}  '
          f'window={crit.kick_window}\n')

    hdr = (f"{'ep':>3} {'verdict':>10} {'suc':>4} {'ncon':>5} {'domf':>6} "
           f"{'poss':>6} {'free':>7} {'kick_sc':>8} {'peak_v':>7} "
           f"{'path':>7} {'net':>6} {'gap':>6}")
    print(hdr)
    print('-' * len(hdr))
    for i, r in enumerate(results):
        suc = '-' if is_suc is None else ('Y' if is_suc[i] else 'N')
        print(f"{i:>3} {r['verdict']:>10} {suc:>4} "
              f"{r.get('n_contacts', 0):>5} "
              f"{r.get('dominant_frac', 0.0):>6.2f} "
              f"{r.get('possession_frac', float('nan')):>6.2f} "
              f"{r.get('free_travel', 0.0):>7.2f} "
              f"{r.get('kick_score', 0.0):>8.2f} "
              f"{r.get('peak_ball_speed', 0.0):>7.2f} "
              f"{r['ball_path']:>7.1f} "
              f"{r['ball_net_disp']:>6.1f} "
              f"{r['final_gap']:>6.2f}")

    n = len(results)
    n_kick = sum(r['is_kick'] for r in results)
    print(f'\nkick rate      {100.0 * n_kick / n:5.1f}%  ({n_kick}/{n})')
    for v in ('KICK', 'PUSH', 'DRIBBLE', 'CARRY', 'NO-CONTACT'):
        c = sum(r['verdict'] == v for r in results)
        if c:
            print(f'  {v:<12} {c}')

    if is_suc is not None:
        n_suc = sum(bool(s) for s in is_suc)
        n_both = sum(bool(s) and r['is_kick'] for s, r in zip(is_suc, results))
        print(f'\ntask success   {100.0 * n_suc / n:5.1f}%  ({n_suc}/{n})')
        print(f'kick AND goal  {100.0 * n_both / n:5.1f}%  ({n_both}/{n})')

    def mean_of(key):
        v = np.array([r.get(key, np.nan) for r in results], dtype=float)
        v = v[np.isfinite(v)]
        return v.mean() if len(v) else float('nan')

    print(f'\nmean contacts per episode  {mean_of("n_contacts"):6.1f}  '
          '(a kick is 1; many means dribbling)')
    print(f'mean dominant release      {mean_of("dominant_frac"):6.2f}  '
          "(share of the ball's path from one release)")
    print(f'mean possession fraction   {mean_of("possession_frac"):6.2f}  '
          '(1.0 = ant on the ball whenever it moves)')
    path, net = mean_of('ball_path'), mean_of('ball_net_disp')
    if np.isfinite(path) and net > 1e-6:
        print(f'mean ball path / net       {path / net:6.2f}  '
              '(1.0 = straight to the goal)')

    ## why the non-kicks failed
    reasons = {}
    for r in results:
        for why in r.get('reasons', []):
            reasons[why] = reasons.get(why, 0) + 1
    if reasons:
        print('\nfailed conditions:')
        for why, c in sorted(reasons.items(), key=lambda kv: -kv[1]):
            print(f'  {c:>3}x  {why}')

    if args.json_out:
        with open(args.json_out, 'w') as f:
            json.dump(dict(criteria=vars(crit), episodes=results), f, indent=2)
        print(f'\n[json] wrote {args.json_out}')

    if args.plot:
        plot_run(rollouts, results, crit,
                 os.path.join(run_dir, 'kick_analysis.png'))

    return 0


if __name__ == '__main__':
    sys.exit(main())