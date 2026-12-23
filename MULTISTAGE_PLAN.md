# Multi-stage planning: walk, dribble, kick, and when to switch (draft, 2026-12-12)

Goal: one diffusion plans walk -> dribble -> kick and decides itself when to change action.

## Facts that shape the design
- One plan segment is 12.8 s (H=128 at 10 Hz). A recorded dribble has ~6 taps and lasts ~22-24 s, so
  dribble + kick does not fit in one segment: K-part stitching (CompDiffuser) is needed anyway.
- Segments overlap by 48 steps (4.8 s). Stitching only works if the training data contains windows that cross the
  switch; separate walk / dribble / kick clips alone never show one.
- Good dribbles end with a still ball (median 0.01 m/s) 0.9 m ahead of the robot: a normal kick start.
- The ball pin works only for K=1: the stitched sampler needs a per-segment version.

## Data: both kinds
1. Single actions (have): 1,994 kicks (+6,000 walk+kick joins), 2,937 walks, 1,379 + 424 good dribbles.
2. Switches, made by joining: last 1-3 taps of a dribble -> kick clip (like build_joined_data.py: matching
   robot-ball pose at the seam, or a short walking leg between them); walk -> first taps of a dribble.
3. A smaller set simulated end to end (dribble, then our kick planner from the state it ended in), keeping
   the episodes that work: real transitions, and the test of whether the joins are realistic.

## When to switch
The data must contain a reason, otherwise the switch is random. The episode goal is the target point of the ball.
Proposed rule for generating data: dribble while the ball is > 3 m from the goal, kick when <= 3 m and the kick line
is within ~30 deg; walk when the robot is > 0.6 m from its stance. The model sees only state + goal, never the rule.
Thresholds to compare: 2, 3 and 4 m (one data file each, plus a mixed one); `gen_dribble_kick.py --thr`.

## Model changes
- Plan = 4D (or 6D, whichever wins the running tests) + skill channels (walk / dribble / kick, from skill_labels.py),
  with a small loss weight: the heading showed that unscaled extra channels take over the loss (90%).
- The predicted skill at each step = the switching decision; the MLP gets it as an input (like the kick marker).
- Network size unchanged (~223 M); only the input/output layers grow.

## Order, each with its own test
1. Kick alone from any start (running). Gate: ball jump on test problems < 0.10 m, clearly more kicks than 50/128.
2. Dribble alone with K segments. Metric: taps that move the ball in the commanded direction, ball not lost.
3. Dribble -> kick. Metrics: switch happened at the right place, strict kick, ball reaches the goal region.
4. Replanning after each tap (the real ball never follows the plan exactly).
