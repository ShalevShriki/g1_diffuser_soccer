"""Checks for tools/analyze_kick.py, on synthesized rollouts with known labels.

    python comp_diffuser_release/tests/test_analyze_kick.py
"""

import json
import os
import pickle
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import analyze_kick as ak  # noqa: E402

DT = 0.05
T = 200


def make_rollout(kind):
    """A 42-D rollout where only the ant xy, ball xy and ball velocity matter."""
    r = np.zeros((T, 42))
    ball = np.zeros(2)
    ant = np.array([-3.0, 0.0])
    bv = np.zeros(2)

    for t in range(T):
        if kind == 'miss':
            ant = ant + np.array([0.0, 0.02])  ## wanders off, never arrives
        elif t < 100:
            ant = ant + (ball - ant) * 0.06    ## approach

        if kind == 'kick' and t == 100:
            bv = np.array([4.0, 0.0])          ## impulse, then the ant stops
        if kind == 'push' and t == 100:
            bv = np.array([0.9, 0.0])          ## a nudge, not a strike
        if kind == 'carry' and t >= 100:
            bv = np.array([0.8, 0.0])
            ant = ball - np.array([0.45, 0.0]) ## stays glued to the ball

        if kind == 'dribble' and t >= 100:
            ## shadow the ball and re-tap it whenever it slows; this is what
            ## the real rollouts do, and judging only the best tap calls it a kick
            ant = ball - np.array([0.9, 0.0])
            if t % 12 == 0:
                bv = np.array([3.0, 0.0])
            bv = bv * 0.80

        ball = ball + bv * DT
        bv = bv * 0.995
        r[t, ak.ANT_XY] = ant
        r[t, ak.BALL_XY] = ball
        r[t, ak.BALL_VEL] = bv
    return r


KINDS = ['kick', 'carry', 'push', 'dribble', 'miss']
EXPECTED = ['KICK', 'CARRY', 'PUSH', 'DRIBBLE', 'NO-CONTACT']


def write_run(dirpath, rollouts, is_suc):
    with open(os.path.join(dirpath, '00_rout.pkl'), 'wb') as f:
        pickle.dump(dict(ep_rollouts_full=rollouts), f)
    with open(os.path.join(dirpath, '00_rollout.json'), 'w') as f:
        json.dump(dict(ep_is_suc=is_suc), f)


def test_verdicts():
    crit = ak.KickCriteria()
    got = [ak.analyze_episode(make_rollout(k), crit)['verdict'] for k in KINDS]
    assert got == EXPECTED, dict(zip(KINDS, got))
    print(f'  {dict(zip(KINDS, got))}')


def test_carry_is_not_reported_as_no_contact():
    """A carry that is still in contact at the final step has no post-release
    window; that must not be mistaken for the ant never reaching the ball."""
    res = ak.analyze_episode(make_rollout('carry'), ak.KickCriteria())
    assert res['verdict'] == 'CARRY', res['verdict']
    assert res['possession_frac'] > 0.9, res['possession_frac']
    assert not res['is_kick']
    print(f"  carry possession={res['possession_frac']:.2f} "
          f"free_travel={res['free_travel']:.2f}")


def test_possession_separates_kick_from_carry():
    crit = ak.KickCriteria()
    kick = ak.analyze_episode(make_rollout('kick'), crit)
    carry = ak.analyze_episode(make_rollout('carry'), crit)
    assert kick['possession_frac'] < carry['possession_frac']
    assert kick['free_travel'] > carry['free_travel']
    print(f"  possession kick={kick['possession_frac']:.2f} "
          f"carry={carry['possession_frac']:.2f}")


def test_dribble_is_not_a_kick():
    """A long run of small taps produces one good-looking tap by chance. The
    verdict must look at the whole episode, not its best moment."""
    crit = ak.KickCriteria()
    res = ak.analyze_episode(make_rollout('dribble'), crit)

    assert res['verdict'] == 'DRIBBLE', res['verdict']
    assert not res['is_kick']
    assert res['n_contacts'] > crit.max_contacts, res['n_contacts']
    assert res['dominant_frac'] < crit.min_dominant_frac, res['dominant_frac']
    ## the trap: the best single release on its own looks like a real kick
    assert res['free_travel'] >= crit.min_free_travel, res['free_travel']
    print(f"  {res['n_contacts']} contacts, best release carries "
          f"{res['dominant_frac']:.0%} of the ball's path")


def test_criteria_are_tunable():
    """Raising the bar past what the kick achieves must demote it."""
    strict = ak.KickCriteria(min_ball_speed=99.0)
    res = ak.analyze_episode(make_rollout('kick'), strict)
    assert not res['is_kick'] and 'impulse (peak speed)' in res['reasons']
    print(f"  strict criteria demote the kick to {res['verdict']}")


def test_end_to_end_cli():
    d = tempfile.mkdtemp()
    write_run(d, [make_rollout(k) for k in KINDS], [True, True, False, False])
    assert ak.main([d, '--json', os.path.join(d, 'out.json')]) == 0
    with open(os.path.join(d, 'out.json')) as f:
        saved = json.load(f)
    assert [e['verdict'] for e in saved['episodes']] == EXPECTED
    print('  cli ran and the json matches')


if __name__ == '__main__':
    for fn in [test_verdicts,
               test_carry_is_not_reported_as_no_contact,
               test_possession_separates_kick_from_carry,
               test_dribble_is_not_a_kick,
               test_criteria_are_tunable,
               test_end_to_end_cli]:
        print(f'{fn.__name__}:')
        fn()
    print('\nall analyze_kick checks passed')