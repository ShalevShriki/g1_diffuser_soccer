# Does the diffusion planner overfit? Evidence for walk → dribble → kick

Status: 2026-12-14. All tests of section 7 are done; a second training of the 14D v4 recipe is running (section 8).

## 1. Short answer

Training the planner for 200,000 steps gives a **worse robot** than training it for 80,000 steps, although the training loss keeps
improving. We tested whether this is overfitting.

| Question | Answer | Evidence |
|---|---|---|
| Is the drop real? | Yes | −13 points of success from 80k to 200k on new layouts, 95% interval [−19, −7], three models |
| Do the models overfit? | Yes, in the fine details of the path, and more with less data | error on new episodes rises while the error on training episodes falls (section 3) |
| Do they memorise training episodes? | The model with the least data does. The others do not, as far as we can measure | section 4 |
| Does overfitting cause the drop? | Open | the drop is largest for the model that overfits most (−22 points), but trainings without overfitting are not better (section 7) |
| What limits the robot? | The last kick | more than half of all failures are kicks that only touch the ball (section 7) |

So "overfitting" is supported. "The planner memorises its training examples" is supported only for the model with the least data.

## 2. The drop in the simulator

Each test uses the same 96 layouts (ball, goal and switching distance) that no model was trained on. An episode is **good** when the robot
does not fall, touches the ball at every tap, does not lose the ball, and ends with a strict kick (ball at least 1.5 m/s and at least 1 m/s faster
than before) within 45° of the goal.

| Model | Training episodes (dribble + kick) | 40k | 80k | 120k | 160k | 200k |
|---|---|---|---|---|---|---|
| 12D v3 | 5,372 | – | 50, 43 | 34 | – | 28 |
| 12D v4 | 9,478 + 2,262 recoveries | – | 51, 40 | 46 | – | 38 |
| 14D v4 | 9,478 + 2,262 recoveries | 38 | 58, 69 | 50 | 46 | 35 |

Good episodes of 96. Two numbers are two repeats of the same test. All models also saw 7,090 walk + kick episodes.

We chose 80k as the best checkpoint on these 96 layouts, so they favour it. The fair comparison uses 192 **new layouts** (two further sets of 96) that played no part in
this choice:

| Model | 80k | 200k | Change in points |
|---|---|---|---|
| 12D v3 (least data) | 49, 61 | 33, 35 | **−22** [−32, −12] |
| 12D v4 | 47, 56 | 46, 39 | −9 [−19, 0] |
| 14D v4 | 58, 59 | 50, 53 | −7 [−17, +3] |
| All three | | | **−13** [−19, −7] |

The drop is real. It is 13 points larger [2, 25] for the model with the least data than for the other two, which lose 8 points [2, 15] on average. For the 14D v4 model alone it is not significant on the new layouts. On the first 96 layouts the
same comparison gave −30 points for this model and −19 for all three; those numbers are too large because of the choice of the checkpoint. **Use the numbers of the
new layouts.**

![Training loss and success](runs/figures/overfit/1_loss_vs_success.png)

*Figure 1. Left: training loss from the logs, mean over 10,000 steps. Right: good episodes with 95% intervals.*

**What gets worse:** the contact with the ball (new layouts, 80k → 200k).

| Model | Kicks that succeed once the robot reaches the kick | Taps that move the ball at least 0.2 m toward the goal |
|---|---|---|
| 12D v3 | **79% → 58%** | 69% → 67% |
| 12D v4 | **78% → 65%** | 71% → 77% |
| 14D v4 | 72% → 73% | **83% → 74%** |

The 12D models lose at the final kick, the 14D model at the taps. **What does not get worse:** the decision between tapping and kicking follows the given distance in
97–100% of the plans at 80k and at 200k.

## 3. Evidence for overfitting: training episodes against new episodes

We generated 1,625 new successful episodes with the same simulator and other random seeds (822 of them without pushes, used for the 12D v3 model).
Every checkpoint gets exactly the same windows, the same noise and the same noise levels. The weights are the averaged (EMA) ones used by the planner.

![Training against new episodes](runs/figures/overfit/2_train_vs_new_loss.png)

*Figure 2. Denoising loss on training episodes and on new episodes, with 95% intervals.*

Paired by episode, from 80k to 200k steps:

| Model | Loss on training episodes | Loss on new episodes | Fine detail, training | **Fine detail, new** |
|---|---|---|---|---|
| 12D v3 (least data) | −12% | **+5.4%** [+4.4, +6.4] | −40% | **+34%** [+29, +39] |
| 12D v4 | −9% | −1.8% [−2.3, −1.3] | −30% | **+6%** [+4, +9] |
| 14D v4 | −8% | −0.7% [−1.0, −0.3] | −30% | **+6%** [+4, +8] |

"Fine detail" is the loss at the low noise levels (below 256 of 512), where the model decides the last centimetres of the path.

Three observations:

1. **All three models get worse on new episodes in the fine details** while they get 30–40% better on training episodes.
2. **Less data, more overfitting.** The two models with about twice the dribble + kick data show a far smaller effect.
3. **The total loss hides it.** High noise levels make up most of the loss and show almost no gap. Watching only the training loss, or only the total
   validation loss, would miss the problem.

![Gap by noise level](runs/figures/overfit/3_gap_by_noise_level.png)

*Figure 3. Loss on new episodes divided by loss on training episodes. 1.0 = no difference.*

**What is learned by heart is tied to the place on the field.** When the same windows are moved and turned so that the robot starts at (0, 0) facing
forward, the advantage on training episodes almost disappears: at 200k the ratio at the finest noise level falls from 3.00 to 1.09 (12D v3), from 1.64 to 1.13
(12D v4) and from 1.49 to 1.08 (14D v4).

## 4. Does the model memorise whole episodes?

![Memorisation tests](runs/figures/overfit/5_memorisation.png)

*Figure 4. Left: share of episodes whose exact path is redrawn. Middle: distance to the nearest training plan. Right: variety of the plans for one start
and goal.*

- **Recall test.** The model gets only the first and the last state of an episode and draws 8 paths. We count the episodes where one of them lies within
  10 cm of the true path.

  | | 80k, training / new | 200k, training / new |
  |---|---|---|
  | 12D v3 | 19% / 18% | **51% / 23%** |
  | 12D v4 | 23% / 25% | 43% / 45% |
  | 14D v4 | 20% / 29% | 42% / 46% |

  The 12D v3 model recalls training episodes it could not recall at 80k. The two models with more data show no such advantage.
- **Copy test.** For new episodes, the generated plans are 4–6% *farther* from the nearest training plan than the real new episodes are. No model answers
  a new problem by copying a training plan.
- **Variety.** Plans for one start and goal become more alike from 80k to 200k: 8.2 → 6.4 cm (12D v3), 10.6 → 8.9 cm (12D v4) and 9.0 → 8.3 cm (14D v4).

## 5. What overfitting does not explain

The 14D v4 model overfits only a little and still gets worse at the touches. Three checks of its plans:

- The planned place of the robot at the first tap is about 8 cm off at 80k and at 200k. The share of plans without a fault does not fall either (68% → 73%).
- **The ball path matters.** We mixed plans of the 80k and the 200k model on 120 unseen layouts and simulated one tap. Good taps: 91% with the 80k plan, 84% with the
  200k plan, and 90% with the 200k plan when only the ball path is taken from the 80k plan (better on 8 layouts, worse on 1, p = 0.04).
- **Weakly planned taps fail in every model.** If the planned ball moves less than 0.3 m in the half second after the touch, 53% of the taps succeed; at 0.6–0.75 m it is 84%.
  First taps of the 14D model are planned weak (below 0.45 m) in 20% of the cases at 80k and 31% at 200k.

Choosing the stronger taps among the 32 candidates raised single taps of the 200k model from 84% to 92% (p = 0.01). In full episodes the gain is
**not** clear: at 200k 44 good of 96 instead of 35 (+9 points [−4, +23]); at 80k 53 instead of 58 and 69 on the first set of layouts, and 63 instead of 58 on a
second, new set.

## 6. Training diagnostics

- **Optimiser.** These runs used a constant learning rate of 1e-4, no weight decay, no dropout and no gradient clipping. The weights kept growing
  (norm 435 at 80k, 516 at 200k for the 14D model).
- **Gradients are small and stable:** norm 0.005–0.010. Clipping at 1.0 would never act.
- **Training and new episodes ask for different changes, most with the least data.** Agreement of the two gradients (1 = same direction, 0 = unrelated, sampling noise
  removed) from 80k to 200k: 0.91 → 0.43 (12D v3), 1.03 → 0.84 (12D v4), 0.98 → 0.72 (14D v4). Measured at the averaged weights, the ones the planner uses. As for
  the loss gap of section 3, the change is by far the largest for the model with the least data.

  ![Agreement of gradients](runs/figures/overfit/4_gradient_agreement.png)

  *Figure 5. Agreement of the gradients of training and new episodes.*
- **Tap against kick: no result.** We looked for a conflict between the two skills. At the last raw weights their gradients agree at 80k (0.66 and 0.88) and not at 200k (0.16 and
  −0.03). At the averaged weights this pattern is gone: 0.47 → 0.65 (12D v3), −0.72 → −0.77 (12D v4), −0.19 → 0.04 (14D v4). A likely reason (not tested): the raw weights carry the noise
  of the last training steps, and both skills ask to undo it. The answer depends on the model and on the weights, so we do **not** claim that the skills conflict, or that this causes the drop.
- **Sharpness.** The same relative change of the weights (20%) raises the loss by 42% at 80k and 52% at 200k (12D v3), by 34% and 49% (12D v4), and by 37% and 45% (14D v4): the later solutions are
  a little more fragile.
- **Hessian.** The largest eigenvalue shows no consistent trend between the models, so we draw no conclusion from it.

## 7. What happens when overfitting is removed?

If overfitting causes the drop, then a training without overfitting must not drop, and its 200k checkpoint should be the best one. Four new trainings of the 14D model:

![Trainings with less overfitting](runs/figures/overfit/7_fixes.png)

*Figure 6. Left: overfitting during the five trainings. Right: good episodes at 80k (open) and 200k (filled) steps.*

| Run | What changes | Gap at 80k → 200k | Good of 192 new layouts, 80k → 200k | Change in points |
|---|---|---|---|---|
| 14D v4 (old) | – | 1.11 → 1.68 | **117** → 103 | −7 [−17, +3] |
| A | every training window is moved and turned at random | 0.99 → **1.02** | 82 → 79 | −2 [−12, +9] |
| B | learning rate falls to 1e-6, weight decay 0.01, dropout 0.1 | 1.10 → 1.35 | 108 → 106 | −1 [−10, +8] |
| C | 22,092 + 5,191 dribble + kick episodes (2.3 times as many) | 1.04 → 1.12 | 102 → 107 | +3 [−7, +12] |
| D | C + moved and turned windows + falling learning rate | 1.00 → **1.00** | 84 → 102 | +9 [0, +19] |

Gap = loss on new / on training episodes at noise levels below 256, same test as in section 3.

1. **Overfitting can be removed.** Moved and turned windows (A, D) keep the gap at 1.00–1.02, and the loss on new episodes keeps falling until 200k.
2. **The four new trainings do not drop:** +2 points on average [−3, +7]. But the drop of the old 14D model is itself not significant on these layouts, and the difference to it (+10 [−1, +20]) is not quite
   either.
3. **Less overfitting does not give a better robot.** Runs A and D overfit least and are 18 [9, 28] and 17 [7, 27] points below the old model at 80k; A does not recover until 200k. Run B overfits almost as
   much as before and does not drop. None of the four is better than the old model at 80k.

So for the models with more data, overfitting is real, but it is **not** what limits the robot. A lower loss on new episodes does not mean more success. For the 12D v3 model (least data, strongest
overfitting, −22 points) we have no such test.

**What limits the robot is the last kick.** In the ten tests of the 14D models (1,920 episodes) 52% are good, and in 28% the robot reaches the ball but only touches it. All other failures together make 20%.
The kick depends on where the plan places the robot:

| Planned place at the kick | Strict kicks |
|---|---|
| 5–25 cm behind the ball and 5–20 cm to its left (the right foot is in line with the ball) | 79% of 683 |
| anywhere else | 57% of 1,017 |

The difference has the same sign in all ten tests. The old model at 80k plans a good place in 60% of the kicks, runs A and D at 80k in only 28% and 17%. Command: `python g1_4d/weak_kicks.py`.

**But the place is not the cause.** On 288 other layouts we chose, among the candidate plans, one with a good place (`ms_server.py --kick-stance`). The share of kicks from a good place
rose from 57% to 78% (old model, 80k) and from 50% to 79% (C, 200k). Strict kicks did not: 181 → 181 and 168 → 173 of 288. Good episodes: 156 → 161 and 150 → 156, together +2 points
[−4, +8]. A good place goes together with a good plan, but choosing by it does not make the kick better.

**Which part loses the kick?** One kick from 200 recorded starts that no model was trained on, with the same start for every row (`g1_4d/kick_test.py`):

| Plan | Strict kicks |
|---|---|
| Recorded path + MLP (three different MLPs) | 70–74% |
| Diffusion, 14D v4 at 80k + MLP | 48% |
| Diffusion, C at 200k + MLP | 56% |

More than one kick in four fails even with a recorded path, so the MLP and the tracker set a limit. (The recorded paths come from kicks that worked, which favours them.) In full episodes the 14D v4 model
already reaches this limit: 71–72% of its kicks work.

The kick plans also have a fault that our planner makes, not the model: the ball is held still until it has moved 0.3 m, and the planned robot then waits behind the ball and jumps 0.28 m in 0.1 s (recorded:
0.08 m; without holding: 0.06 m). Smoothing this jump raises single kicks (48% → 59% and 56% → 64%), but not full episodes: 218 → 226 and 205 → 198 good of 384 new layouts, together +0.1
points [−4.4, +4.7]. Planning without holding the ball (`--free-ball`) also helps the 14D v4 model on single kicks (48% → 60%) but not in full episodes: with two tries allowed, 274 → 269 good of 384 layouts,
−1 point [−7, +5], and at the first try 230 → 196, −9 [−15, −2].

**A second try helps.** After a weak kick the ball usually lies still about half a metre in front of the robot, still on the way to the goal, so the planner can plan again and kick once more (`sim_multistage.py --kick-tries 2`,
no new training). On 384 new layouts, counted in the same episodes:

| Model | Good at the first try | Good within two tries | Gain in points |
|---|---|---|---|
| 14D v4, 80k | 230 (60%) | **274 (71%)** | +11 [8, 15] |
| C, 200k | 212 (55%) | **261 (68%)** | +13 [9, 16] |

This is the only change so far that clearly improves full episodes. It changes the task rules, not the planner: every other number in this report allows one kick and must be compared with the first-try column.
With two tries the largest remaining failures are falls (40 and 51 of 384) and kicks that are weak twice (35 and 25).

## 8. Limits

- Over all 864 layouts that played no part in choosing the checkpoint, the 14D v4 model at 80k reaches 491 good episodes (57%) and C at 200k 462 (53%). The 61% of section 7 is the result of 192 of them.
- Two runs of the same test can differ by 11 episodes of 96. Differences below about 10 points need repeats.
- Each model was trained once. Differences between recipes of about 10 points may come from the random start of a training. A second training of the 14D v4 recipe is running.
- For the two v4 models, the training and the new episodes do not have exactly the same mix of plain and pushed episodes. The comparison between
  checkpoints is not affected, the absolute gap may be.
- The checks of section 5 were made only for the 14D v4 model. Each gradient value comes from one set of windows and has no interval.

## 9. Text for the paper

> **Training dynamics and generalization.** Closed-loop success of the multi-stage planner peaks early: averaged over three models, it drops by 13 percentage points
> (95% CI [7, 19]; 192 layouts not used for choosing the checkpoint) between 80k and 200k training steps, while the training loss decreases by 8–10%. To test whether this reflects overfitting, we
> evaluated every checkpoint on held-out episodes using identical windows, noise samples and diffusion timesteps. Between 80k and 200k steps the denoising loss at low noise
> levels (t < 256) decreases by 30–40% on training episodes but increases on held-out episodes for all three models, by 34% for the model trained on 5,372 dribble-and-kick
> episodes and by 6% for the two models trained on roughly twice as many. The aggregate loss, which is dominated by high noise levels, largely hides this effect.
> Given only the first and last state, the model with the least data reproduces 51% of its training paths to within 10 cm, compared with 23% of held-out paths; at 80k steps these
> rates are equal (19% and 18%). We find no such recall advantage for the two models trained on more data, and no model answers held-out problems with near copies of
> training plans. The closed-loop drop follows the same order: 22 points for the model trained on the least data, 9 and 7 points for the other two. However, removing the generalization
> gap by random rigid transformations of the training windows did not improve closed-loop success: this model generalized best in terms of denoising loss and performed worst in simulation (43% against
> 61% at 80k steps). Held-out denoising loss is therefore not a sufficient criterion for selecting planner checkpoints.

## 10. How to reproduce

| Result | Command |
|---|---|
| Sections 3–6, one model | `ARGS="--run runs/diffusion12d_ms_v3 --held ~/g1_diffusion/data/heldout_v3.npz --skip-train 1061 --out runs/overfit/h12v3.json" sbatch slurm/overfit.sbatch` |
| Success table | `python g1_4d/ckpt_table.py` |
| Training loss from the logs | `python g1_4d/train_curve.py v3=208237 v4=209114 14d=209115 --out runs/overfit/train_curves.json` |
| Weak taps | `python g1_4d/weak_taps.py` |
| Mixed plans | `python g1_4d/swap_test.py`, then `python g1_4d/tap_test.py sim` |
| Figures (PNG and PDF) | `python g1_4d/fig_overfit.py` → `runs/figures/overfit/` |

## 11. Update 2026-12-16: the same recipe trained twice

A second training of the old 14D recipe (`diffusion14d_v4_rep2`, label 60000 = 80k steps; it stopped at 135k when the project disk filled up),
384 layouts (seeds 78, 79, 83, 84), one kick: 198 good (52%) against 228 (59%) for the first training, −7.8 points [−14.8, −0.5]; strict kicks 223 against 250.
So two trainings of one recipe differ by about 8 points. The gaps of trainings B and C to the old model (−5) are within that; those of A and D at 80k (−18, −17) are not.
"The old 14D at 80k is the best" holds for that checkpoint, not for the recipe.
