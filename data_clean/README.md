# G1 soccer data: the clean set behind the current 14D model

This folder holds every data file used to train the current best G1 soccer model (walk → dribble → kick).
It also has the files those were built from, and the recipe for each. Written 2026-12-20; the git copy, the md5 lists
and the cloud copy on OneDrive (section 0) were added the same day. **What exactly ran in the 14D training, and how to
restore or retrain it: `TRAINING_14D.md`** (2026-12-23).

The model is the **14D diffusion `diffusion14d_ms_v4` (checkpoint label `state_40000` = 80k steps)**, plus the reference MLP
**`mlp6d_taps_aug8`**, plus the frozen CF-Track tracker. Code: `/home/projects/crml-prj10844/g1_4d_mlp` (README.md and PROGRESS.md there).

- **The same folder is in three places** (section 0): on the cluster (`~/g1_diffusion/data_clean`, all the data), in git
  (`data_clean/` of the GitHub repo `ShalevShriki/g1_diffuser_soccer`, formerly G1_4d_mlp: this README, the file lists, the scripts, no data) and on OneDrive
  (Technion Microsoft 365 account, folder `G1_4d_mlp_data_clean`: all the data, for use off the cluster).
- **On the cluster nothing is a copy.** Every data file is a *hard link* to the file in `~/g1_diffusion/data/`: the same bytes, using
  no extra disk space. Folders named `*_symlinks` hold symlinks into the project (hard links across that border are refused).
- The project path `/home/projects/crml-prj10844/g1_4d_mlp/data_clean` is a symlink to this folder.
- Every file, with its size, episode count and original path: `MANIFEST.tsv`. The md5 of every file: `MD5SUMS`.

---

## 0. Where the files are

| Where | What | How to get it |
|---|---|---|
| Cluster: `~/g1_diffusion/data_clean` (= `g1_4d_mlp/data_clean` in the project) | everything, as hard links and symlinks | already there |
| Cluster: any git checkout of the repo, e.g. `~/g1_diffusion/G1_4d_mlp_repo` | the same, rebuilt from the originals | `bash data_clean/link_data.sh` |
| git: `data_clean/` of `git@github.com:ShalevShriki/g1_diffuser_soccer.git` (the old name G1_4d_mlp redirects) | this README, `TRAINING_14D.md` (+ `_code.md5`, `_pip_freeze.txt`), `MANIFEST.tsv`, `MD5SUMS`, `LINKS.tsv`, `TARS.md5`, the scripts, the empty folders | `git clone` |
| OneDrive (Technion Microsoft 365), **My files > `G1_4d_mlp_data_clean`** | everything (76 GB): data, the two models with all 5 checkpoints of the 14D run, the human clips | `bash data_clean/fetch_from_cloud.sh` |

**Status: uploaded to My files 2026-12-23 (17:47-21:17 from the login node, ~3 MB/s): 87 files, 76.4 GB (71.1 GiB).**
`rclone check` found 0 differences (OneDrive's QuickXorHash of each file against the file on the cluster). Web address (owner's
account): `https://technionmail-my.sharepoint.com/personal/<user>_campus_technion_ac_il/Documents/G1_4d_mlp_data_clean`.
Only the account owner sees the folder until it is shared from OneDrive. The first upload (2026-12-20) went to a hidden drive of
the same account (pitfall 8); its 87 files have the same OneDrive hashes as the new copy.

**Four checkpoints are only in the cloud.** `state_0`, `state_80000`, `state_120000` and `state_160000.pt` of the 14D run (not used;
md5s in `MD5SUMS.old_ckpt`) were deleted from the run folder on the cluster on 2026-12-23 at 19:26 by the planned disk
cleanup (step P5, intermediate checkpoints; log `~/g1_diffusion/cleanup/deleted_2026-12-23.log`), after the upload. OneDrive
has them; on the cluster `6_models_symlinks/diffusion14d_ms_v4/` now has only `state_40000.pt` (the one in use) and the config files.

**`link_data.sh` (cluster).** Hard-links every row of `MANIFEST.tsv` from its `original_path` (and its `.parts` folder when
`parts_files` is filled), symlinks the rows of `LINKS.tsv` (models, human clips), and makes a symlink wherever a hard link is
refused. It never deletes and leaves existing files alone; at the end it checks every size. `CHECK=md5` also checks every md5
(a few minutes). Originals of another user: `G1_HOME=/home/<owner>/g1_diffusion`.

**On OneDrive** the folder looks like this one, with two differences:
- the `*_symlinks` folders hold real files (the 14D run folder with all 5 checkpoints; `MD5SUMS.old_ckpt` has the 4 we do not use);
- every `<file>.parts` folder is one file `<file>.parts.tar` (70,800 small pickles are far too slow in the cloud), and
  `0_sources_symlinks/OmniContact-Dataset` is `OmniContact-Dataset.tar`. Their md5s are in `TARS.md5`.

**rclone** (https://rclone.org) is installed on the cluster in `~/.local/bin/rclone` (v1.76.1, checksum checked), with the remote
`onedrive` (`~/.config/rclone/rclone.conf`). Google Drive was tried first: rclone's shared Google app was over Google's sign-in
limit, and a free Gmail Drive holds only 15 GB. A new remote: `rclone config create onedrive onedrive`, then log in with the
Technion account in the browser that opens (from Cursor the link opens on your own computer; port 53682 must be forwarded).
Then check that the remote is the drive called "OneDrive" (= My files), not a hidden one (pitfall 8).

**Upload (cluster, once).** `bash data_clean/upload_to_cloud.sh` (default `REMOTE=onedrive:G1_4d_mlp_data_clean`), then commit
the new `TARS.md5`. It writes the tars to the login node's local disk first (`STAGE`, ~22 GB, removed at the end), uploads
everything, and ends with `rclone check`: every file in the cloud is compared with the local one (size and OneDrive's hash).
Running it again resumes. `NO_OLD_CKPT=1` / `NO_SOURCES=1` leave out the unused checkpoints / the human clips.

**Download (anywhere).** With rclone and a remote that sees the folder: `bash data_clean/fetch_from_cloud.sh [DEST]` downloads,
checks the tars' md5, unpacks them and checks every file against `MD5SUMS`. Without rclone: the owner shares the folder in
OneDrive; download it from the OneDrive web page, put the files in place and run the script with `NO_DOWNLOAD=1`. Needs ~80 GB free.
After a download the 14D checkpoint still opens `~/g1_diffusion/data/multistage_v4.npz` and `.planner.npz` (pitfall 1):
make that folder and symlink both files into it.

**The project checkout.** There `g1_4d_mlp/data_clean` is an untracked symlink, while git now has a real `data_clean/` folder.
Git commits are made in a clone in home (`~/g1_diffusion/G1_4d_mlp_repo`), because the project disk turns new files into 0 bytes
(pitfall 4). When the project takes writes again and you `git pull` there: first `rm g1_4d_mlp/data_clean` (only the symlink;
the data stays in home), pull, then `bash data_clean/link_data.sh` (it makes symlinks there, as hard links into home are refused).

---

## 1. Quick start

| Part | File | Trained on |
|---|---|---|
| Diffusion (plans the path, the switch to the kick and the action) | `6_models_symlinks/diffusion14d_ms_v4/state_40000.pt` (+ the `*.pkl` configs next to it) | `4_diffusion14d_train/multistage_v4.npz` |
| MLP (14D plan → 53D whole-body reference) | `6_models_symlinks/mlp6d_taps_aug8/mlp.npz` | `5_mlp_train/mlp6d_taps_aug8_features/` |
| CF-Track (balance, joints) | ONNX inside `g1_4d_mlp/OmniContact_sim2sim/` | not trained by us |

To try the model with videos (runs on the login GPU or with `sbatch`; writes to `~/g1_diffusion/try/<model>_<task>_s<seed>/`):
```
bash ~/g1_diffusion/try/try_model.sh 14dim dribble 3 700        # walk, dribble, kick until the ball is in the goal
DIST=6 bash ~/g1_diffusion/try/try_model.sh 14dim dribble 3 700 # longer dribble: goal 6 m from the ball
bash ~/g1_diffusion/try/try_model.sh 14dim kick 3 700           # one kick, ball 1.5-2.5 m from the goal
```
The script's own header lists the other models and options.

What it reaches (closed loop in MuJoCo). "At the goal" = the ball passes within 0.45 m of the goal point and the robot does not fall:

| Test | Result |
|---|---|
| Walk → dribble → kick, keep trying until the goal, kick from 2 m, goal shown at most 4 m ahead; 192 new layouts (seeds 90, 91) | **167 / 192 at the goal (87%)**, 22 falls |
| Same, and the robot must still stand at the end (seed 94) | 87 / 96 (91%) |
| Goal 6 m / 10 m from the ball (seed 89, 48 each) | 43 (90%) / 31 (65%) |
| One kick only, ball 1.5-2.5 m from the goal (seeds 92, 93) | 36 / 192 at the goal (19%), 128 strict kicks |
| Old setting, one kick allowed, 864 layouts | 57% "good" (no fall, taps touch, strict kick within 45°) |

The settings of the first rows are not in the project code. They are in `~/g1_diffusion/bump/server_ms2.py` and `sim_ms3.py`:
`--until-goal --tell-thr 2 --carrot 4`. The project's `g1_4d/ms_server.py` and `sim_multistage.py` are the older versions.

---

## 2. Folder map

```
data_clean/
├── README.md, MANIFEST.tsv, MD5SUMS (+ .old_ckpt), LINKS.tsv, TARS.md5   docs and file lists (also in git)
├── TRAINING_14D.md (+ _code.md5, _pip_freeze.txt)                         what ran in the 14D training, how to restore it
├── link_data.sh, upload_to_cloud.sh, fetch_from_cloud.sh                   section 0
├── 0_sources_symlinks/OmniContact-Dataset     human soccer clips (Hugging Face), the root of all recorded kicks
├── 1_kick/                                    walk -> ONE kick, no dribbling
│   ├── a_recorded/          g1soccer_kick_big.npz (+ _heldout)     CFgen + human kicks replayed through CF-Track
│   ├── b_generated/         gen_0..3.npz                            edited human clips + mirrored CFgen, simulated
│   ├── c_strict_right_foot/ g1soccer_kicks_right.npz                only strict right-foot kicks of a + b
│   ├── d_walk_joined_to_kick/ g1soccer_kicks_joined_clean.npz       recorded walks joined to c  -> "kick" rows of the 14D data
│   └── e_kick_library/      kick_library.npz (+ _stats)             kicks the dribble generator continues with
├── 2_walk/                  walk_0.npz, walk_1.npz                  walking to poses / to the kick stance (input of 1d)
├── 3_dribble/                                 everything with taps
│   ├── a_taps_only/         dribble_v2.npz, dribble_v2_fast.npz     dribbling, no kick       -> MLP only
│   ├── b_dribble_then_kick/ dk_thr234, dk2_0, dk2_1 (+ .parts)      walk -> taps -> kick     -> 14D + MLP
│   ├── c_recovery_ball_moved/ bump_0, bump_1 (+ .parts)             ball moved mid-run       -> 14D
│   └── d_heldout_never_trained/ held_plain, held_bump (+ .parts)    test only (seeds 101, 102)
├── 4_diffusion14d_train/    multistage_v4.npz (+ .planner.npz), heldout_v4.npz      EXACTLY what the 14D model reads
├── 5_mlp_train/             mlp_taps.npz, mlp6d_taps_aug8_features/, kick_labels_symlinks/  EXACTLY what the MLP read
├── 6_models_symlinks/       diffusion14d_ms_v4 -> run folder, mlp6d_taps_aug8 -> run folder
└── 9_not_for_14d/           other experiments, NOT used by the current model (kept so nobody mixes them in)
    ├── a_14d_kicks_only/        multistage_v4_kickonly.npz   the 7,090 walk -> kick rows of v4 (14D kick-only test)
    ├── b_4d_kick_model_uncleaned/ g1soccer_kicks_joined.npz  before heading repair; used by the 4D kick model
    └── c_v5_more_data/          multistage_v5.npz + sources/ dk5_*, bump5_* (2.3x the data; not better)
```
The letters a, b, c… follow the order in which each file was built from the one before.

---

## 3. How the data flows

```
OmniContact-Dataset (human clips)      CFgen (scripted kicks / walks / taps, CF-Track in MuJoCo)
        │                                        │
        ├──► 1a g1soccer_kick_big(+_heldout) ◄───┤
        ├──► 1b gen_0..3 ◄───────────────────────┤
        │          └──► 1c g1soccer_kicks_right ─┐
        │                                        ├──► 1d g1soccer_kicks_joined_clean ──► 1e kick_library
        │                2_walk walk_0/1 ────────┘                     │                    │
        │                                                              │      3b dk_thr234 ─┴─► 1e kick_library_stats
        │                                                              │      3b dk2_0/1, 3c bump_0/1  (use 1e)
        │                                                              ▼             │
        │                        4 multistage_v4.npz  ◄── "kick" rows ─┘             │ good episodes + recoveries
        │                               ▲ ◄──────────────────────────────────────────┘
        │                               └──► 14D diffusion diffusion14d_ms_v4
        │
        │      3a dribble_v2(_fast) + 3b dk_thr234 ──► 5 mlp_taps.npz
        └──► 1a + 1b + 5 mlp_taps ──► 5 mlp6d_taps_aug8_features ──► MLP mlp6d_taps_aug8
   3d held_plain / held_bump ──► 4 heldout_v4.npz   (checks only, never trained on)
```

---

## 4. Every file

Hours are at 50 Hz. "Good" (generator files, `ep_good`) = no fall, every tap touched the ball, ball not lost, and a strict kick
(ball ≥ 1.5 m/s) within 45° of the goal. Only good episodes (plus recoveries) go into training.

### 1_kick: walk → one kick
| File | Episodes | What | Made by |
|---|---|---|---|
| `g1soccer_kick_big.npz` | 5,016 (16 h) | 2,847 CFgen + 2,169 human kicks (HF train split) replayed through CF-Track; 85% are touches, not kicks | merge of `~/g1_diffusion/data/shards/` (`OmniContact_sim2sim/deploy_omnicontact/merge_kick_shards.py`; `/home/projects/crml-prj10844/CONVERSION_PROGRESS.md`) |
| `g1soccer_kick_big_heldout.npz` | 642 | human kicks of the HF **test** split: MLP test set | same |
| `gen_0..3.npz` | 11,931 (44 h) | new kicks: human clips mirrored / with a still ball / faster, and mirrored CFgen; 3 random turns each | `SHARD=i NSHARD=4 sbatch slurm/gen_kicks.sbatch` (`g1_4d/gen_kicks.py`) |
| `g1soccer_kicks_right.npz` | 1,994 | strict kicks only, right foot (left ones mirrored), no falls, HF test clips left out, cut 2 s after the kick | `python g1_4d/build_kick_only_data.py --out …/g1soccer_kicks_right.npz` |
| `g1soccer_kicks_joined_clean.npz` | 7,734 (18.8 h) | recorded walks joined to the kicks: 6,000 new starts (1,000 per 0.4 m bin from 0.4 to 2.8 m, 750 per direction sector) + the originals; headings repaired, 260 "bend down to the ball" clips dropped | `python g1_4d/build_joined_data.py --n 6000 --clean --out …` |
| `kick_library.npz` | 699 clips, 5,886 entry points | human kicks the dribble generator switches to | `python g1_4d/kick_library.py` (reads joined_clean) |
| `kick_library_stats.npz` | - | how often each clip gave a kick: makes the generator prefer good clips (`--clip-stats --top 150`) | `python g1_4d/kick_library.py stats dk_thr234.npz` |

### 2_walk
| File | Episodes (good) | What | Made by |
|---|---|---|---|
| `walk_0.npz`, `walk_1.npz` | 2 x 2,000 (1,490 / 1,447) | 1-3 legs: walk to a random pose 0.5-3.5 m away, or to the right-foot kick stance behind the ball; stand 0.5-2.5 s | `KIND=walk N=4000 SEED=31 SHARD="0 2"` (and `"1 2"`) `OUT=walk/walk_0.npz sbatch slurm/gen_skills.sbatch` |

### 3_dribble
| File | Episodes (good) | What | Made by (`slurm/gen_skills.sbatch`) |
|---|---|---|---|
| `a_taps_only/dribble_v2_fast.npz` | 2,000 (659) | 4-10 small right-foot taps, 30% chance of a 30-90° turn, short pauses | `KIND=dribble N=2000 SEED=21 ARGS="--n-taps-range 4 10 --turn-prob 0.3 --fast"` |
| `a_taps_only/dribble_v2.npz` | 2,000 (720) | same with normal pauses | `SEED=22`, same without `--fast` |
| `b_dribble_then_kick/dk_thr234.npz` | 6,000 (1,061) | walk to the ball, tap toward the goal until the ball is closer than `thr` (2, 3 or 4 m) to the goal, then a human kick from the library. First version | `KIND=dribble_kick N=6000 SEED=41 SHARD="0 1" ARGS="--thr 2 3 4"` |
| `b_dribble_then_kick/dk2_0.npz`, `dk2_1.npz` | 2 x 6,000 (2,139 / 2,172) | better version: step into a stand after the kick, prefer clips that worked | `N=12000 SEED=61 SHARD="0 2"` / `"1 2"`, `ARGS="--thr 2 3 4 --stand-end --clip-stats --top 150"` |
| `c_recovery_ball_moved/bump_0.npz`, `bump_1.npz` | 2 x 6,000 (2,051 / 2,055) | after 1-2 taps the ball is moved 0.35-1.7 m in any direction and the scripted expert must recover; only what follows is saved | `SEED=71`, as dk2 plus `--bump` (job script not kept; settings as in `runs/bump_test`) |
| `d_heldout_never_trained/held_plain.npz` | 2,400 (822) | dribble → kick, new layouts: tests only | `SEED=101` |
| `d_heldout_never_trained/held_bump.npz` | 2,400 (803) | recovery runs, new layouts: tests only | `SEED=102`, `--bump` |

`.parts/` next to a file = one pickle per simulated episode (the full record, including the real pelvis, `thr` and the switch tick).
`build_multistage_data.py --recover` and `--salvage` read them, so keep them with their `.npz`.

### 4_diffusion14d_train: what the 14D model reads
| File | Episodes | What |
|---|---|---|
| `multistage_v4.npz` | 18,830 (82.9 h) | **the training file.** 9,478 dribble → kick (good episodes of dk_thr234 1,061 + dk2 4,311 + bump 4,106) + 2,262 recoveries (the part after the last bad tap of runs that still kicked well) + 7,090 walk → kick (from joined_clean). Switching distance 2 / 3 / 4 m: 6,366 / 6,200 / 6,264 |
| `multistage_v4.planner.npz` | same, 4 rows each | small copy used **at planning time** (normaliser + end-state templates); made automatically by `planner_file()` in `g1_soccer_dset.py` |
| `heldout_v4.npz` | 1,626 | 1,625 good episodes of held_plain + held_bump in the same format (1 kick row is required by the builder). Loss on unseen data, `OVERFITTING_REPORT.md` |

Built with (in `g1_4d_mlp/`, `K=~/g1_diffusion/data/dribble_kick`):
```
python g1_4d/build_multistage_data.py --neutral-actions --kick-approach 0.5 --recover \
    --dribble-kicks $K/dk_thr234.npz $K/dk2_0.npz $K/dk2_1.npz $K/bump_0.npz $K/bump_1.npz \
    --out ~/g1_diffusion/data/multistage_v4.npz                        # --kicks defaults to g1soccer_kicks_joined_clean.npz
python g1_4d/build_multistage_data.py --dribble-kicks $K/held_plain.npz $K/held_bump.npz \
    --neutral-actions --kick-approach 0.5 --max-kicks 1 --out ~/g1_diffusion/data/heldout_v4.npz
```
- `--neutral-actions`: the action is "walk" except from 0.5 s before a tap to 0.8 s after it ("dribble"), and from 0.5 s before the kick ("kick").
  So every place where we plan again starts as "walk".
- `--recover`: adds the recoveries, read from the `.parts` folders.

14D training: `slurm/diffusion4d.sbatch` with `DATA=~/g1_diffusion/data/multistage_v4.npz CONFIG=g1Soc_o14d_DiTd768_PadBuf_ts512_fs4_h128_ovlp48
LOGBASE=…/runs/diffusion14d_ms_v4 STEPS=200000 SAVES=5` (job 209115, 2026-12-12). It ran 200k steps; we use the 80k checkpoint.

### 5_mlp_train: what the MLP read
| File | What |
|---|---|
| `mlp_taps.npz` | 2,440 good episodes with several touches (1,061 dribble → kick from dk_thr234 + 1,379 taps-only from dribble_v2 / _fast), teleports between pieces smoothed (`heal_resets`); 14.5 h. `python g1_4d/build_tap_data.py --out …/mlp_taps.npz` |
| `mlp6d_taps_aug8_features/` | the training arrays: X (250 inputs) / Y (180 outputs). Train 12,348 episodes (8.78 M samples), val 1,641, test 1,864. Sources (in `feat_cfg.json`): kick_big, gen_0..3, mlp_taps; test = kick_big_heldout |
| `kick_labels_symlinks/` | kick outcome / foot per episode of kick_big. The builder looks for them in `g1_4d_mlp/data/labels_<file>.npz`, not here |

```
python g1_4d/build_mlp_data.py --out ~/g1_diffusion/data/mlp_sets/mlp6d_taps_aug8 --plan-dim 6 --foot-mode right \
    --kick-marker --marker-at touches --extra-npz ~/g1_diffusion/data/gen/gen_{0,1,2,3}.npz ~/g1_diffusion/data/mlp_taps.npz
python g1_4d/train_mlp.py --data ~/g1_diffusion/data/mlp_sets/mlp6d_taps_aug8 --out runs/mlp6d_taps_aug8 --steps 20000 \
    --wd 0.01 --hidden 512 --layers 3 --dropout 0.2 --noise 2 --win-ball-shift 0.08 --win-pelvis-jitter 0.02
```
The MLP trains in about 1 min (3 x 512, 0.75 M parameters).

### 9_not_for_14d
| File | Why it is kept | Result |
|---|---|---|
| `a_14d_kicks_only/multistage_v4_kickonly.npz` | the 7,090 `ep_source == "kick"` episodes of v4, cut out with numpy; run `~/g1_diffusion/kickonly/diffusion14d_kickonly` (80k steps) | one kick: 29 / 192 at the goal (15%) against 36 (19%) for the 14D trained on everything: no gain |
| `b_4d_kick_model_uncleaned/g1soccer_kicks_joined.npz` | joined data before the heading repair (7,994 episodes). Trained `runs/diffusion4d_joined` (the "4D kicks only" model in comparisons) | - |
| `c_v5_more_data/` | v4 + 36,000 more simulated runs (`dk5_*` seed 201, `bump5_*` seed 202): 34,373 episodes. Trained `runs/diffusion14d_v5`. Built by `slurm/build_v5.sbatch` | 53% / 68% good (one / two kicks) against 57% / 71%: more data did not help |

The 6D kick model (`runs/diffusion6d_joined_hw05`) was trained on `1_kick/d_walk_joined_to_kick/g1soccer_kicks_joined_clean.npz`.

---

## 5. File format

All episode files are flat: the steps of all episodes one after another in `observations` (N x D, float32), with `ep_length[i]` steps
for episode i (start = cumsum). Steps are **50 Hz**. The diffusion takes every 5th (`frame_skip` 5 = 10 Hz). The run name
says "fs4" but the value is 5. `actions` = 29 joint targets (the diffusion does not use them; the generator files have none).

**Columns 0-52 (the 53D state, `state_names`):**
| Columns | Meaning |
|---|---|
| 0-1 | pelvis x, y |
| 2 | pelvis z |
| 3-4 | heading cos, sin |
| 5-7, 8-10 | left / right ankle x, y, z |
| 11-13 | ball x, y, z |
| 14-15 | ball vx, vy |
| 16-17 | left / right foot contact |
| 18-21 | right / left ankle vx, vy |
| 22-23 | pelvis roll, pitch |
| 24-52 | 29 joint angles |

**Extra columns of `multistage_*`:**
| Columns | Meaning |
|---|---|
| 53-54 | goal x, y |
| 55-57 | action one-hot: walk, dribble, kick |
| 58 | switching distance of the episode (2, 3 or 4 m; constant) |
| 59-60 | pelvis - ball, squashed so that it is precise near the ball (`planner_ms_desc.squash`) |

**The 14D plan** = columns `(0, 1, 11, 12, 3, 4, 53, 54, 58, 55, 56, 57, 59, 60)`, with loss weights
`1, 1, 1, 1, 0.05, 0.05, 0.1, 0.1, 0.02, 0.02, 0.02, 0.02, 0.3, 0.3`. Horizon 128 steps (12.8 s), overlap 48, falls dropped.

**Episode fields:**
- `ep_source`: `kick` (walk → kick) / `dribble_kick` / `recover`
- `ep_switch_thr`, `ep_switch_tick`: the switching distance, and the step where the plan switches to the kick
- `ep_kick_tick`: the strike; for `dribble_kick` rows it is the start of the kick piece
- `ep_goal`: goal x, y, z
- `ep_fell`, `ep_touched`
- Generator files also have: `ep_good`, `ep_seed`, `ep_n_taps`, `ep_outcome`, `ep_kick_speed`, `ep_goal_err`, plus per-step `phase`, `skill`, `piece`

**Frame:** `plan_frame = robot`. Each episode is moved so that the robot starts at (0, 0) facing +x. Right-foot kicks only.

---

## 6. Seeds: never test on the training seeds

`ep_seed // 1,000,000` = the seed of the run that made the episode.

| Use | Seeds |
|---|---|
| Training data | 21, 22 (dribble), 31 (walk), 41, 61 (dribble → kick), 71 (bump), 201, 202 (v5 only) |
| Held-out data | 101, 102 |
| Closed-loop tests so far | 77-94, 500, 600, 700 |

A test seed gives the same layouts as `gen_dribble_kick.py` with that seed. **Pick a new seed for a new test.**

---

## 7. Pitfalls

1. **The checkpoint points at the OLD path.** `dataset_config.pkl` of the 14D run says `~/g1_diffusion/data/multistage_v4.npz`.
   The planner opens `multistage_v4.planner.npz` next to it and compares its date with the big file's.
   If either file is missing at the old path, the model does not load. The files here are the same files (hard links), so keep
   both names, or put a symlink at the old path before removing `~/g1_diffusion/data/`.
2. **Code defaults also read `~/g1_diffusion/data/`**: `kick_library.py`, all `build_*` scripts and `gen_dribble_kick.py`.
   Pass paths explicitly when working from this folder.
3. **Hard links:** deleting one name frees no disk while the other name exists. `np.savez` to a path makes a NEW file there,
   and the other name keeps the old bytes. Never edit a file in place; write a new name.
4. **The project disk is over its limit** (501 GB used, 200 GB limit, since about 2026-12-15). A file newly written under
   `/home/projects/crml-prj10844` comes out **0 bytes**; only deletes and symlinks work there. That is why this folder lives in home.
   Git objects too: a `git commit` in the project checkout would write empty objects, so commit from `~/g1_diffusion/G1_4d_mlp_repo`.
   Check with `lfs quota -h -p 10844 /home`.
5. **Checkpoint labels lag one save:** `state_40000.pt` = 80k steps (save every 39,999 steps, label every 40,000).
   200k steps is worse (`OVERFITTING_REPORT.md`).
6. **Left out on purpose** (still in `~/g1_diffusion/data/`):
   - `multistage_thr{2,3,4,234}.npz`: built before the teleport repair, do not use
   - `gen/buggy_chain_20261210`, `gen/tmp_gen`: broken first shards
   - `multistage_v3`, `multistage_thr234_first(_v2)`, `heldout_v3`: older 10/12-dim models
   - `mlp_taps_v2.npz`, `mlp_sets/mlp_taps_aug8`, `mlp_sets/mlp6d_taps_v2`: other MLPs, not better
   - `dribble/dribble_0.npz`: dribble v1
   - `shards/`: raw recordings, merged into kick_big
   - `g1soccer_kicks_right_bg.npz`: ball-goal frame test
   - `g1soccer_kick_full / _test / _try4`, `cfgen_test`, `hf_test`: early tests
7. **A "touch" is not a kick:** report kicks by ball speed (`g1_4d/kick_outcome.py`) and goals (`at_goal`), not "touched".
8. **rclone can pick a hidden OneDrive drive.** `rclone config create onedrive onedrive` (and `config update`) chose the account's
   hidden drive "PersonalCacheLibrary" without asking, so the 2026-12-20 upload did not show in My files
   (it went to `.../Lists/PersonalCacheLibrary/G1_4d_mlp_data_clean`). The right drive is the one named "OneDrive"
   (Microsoft Graph `GET /me/drive`; web address `.../personal/<user>/Documents`). Fix: put its id on the `drive_id` line of
   `~/.config/rclone/rclone.conf` by hand (`config update` logs in again and picks the wrong drive again), then upload a test file
   and look for it in My files.
