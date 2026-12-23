# The 14D training (`diffusion14d_ms_v4`): exactly what ran, and how to restore it

Record written 2026-12-23 from the run's own files: `args.json`, the configs saved next to the checkpoints, the job log
`g1_4d_mlp/slurm/logs/g4d14v4_209115.out`, file dates and checksums. Everything below was checked against those files.
All checksums are md5; data checksums are in `MD5SUMS`.

| | |
|---|---|
| Run | `diffusion14d_ms_v4`, Slurm job **209115** (`g4d14v4`), started **2026-12-12 21:14:38**, finished 2026-12-13 06:11 |
| Machine | 1 x NVIDIA RTX A6000 (48 GB); ~16 s per 100 steps, ~9 h for 200,000 steps |
| Software | conda env `compdfu_ogb_release`: Python 3.9.20, torch 2.5.0+cu124, numpy 1.26.4 (all packages: `TRAINING_14D_pip_freeze.txt`) |
| Data | **one file**: `4_diffusion14d_train/multistage_v4.npz`, md5 `98fdfad1bd1541c71c96ea4c672b2096` (section 2) |
| Code | commit `0b92372` **plus changes that were not committed at the time**; restorable from commit `1c3eb9e` (section 3) |
| Settings | config `g1Soc_o14d_DiTd768_PadBuf_ts512_fs4_h128_ovlp48`, 200,000 steps, batch 128 (section 4) |
| Model in use | `state_40000.pt` = the weights after **79,998 steps** (labels lag one save, section 6), md5 `9698537521bf2e561ccd6c7179d5652d` |

---

## 1. Restore the trained model (no training)

Get these files (cluster: `data_clean/`; OneDrive: My files > `G1_4d_mlp_data_clean`, README section 0) and check them with
`md5sum -c MD5SUMS`:

| File | md5 |
|---|---|
| `6_models_symlinks/diffusion14d_ms_v4/state_40000.pt` | `9698537521bf2e561ccd6c7179d5652d` |
| `6_models_symlinks/diffusion14d_ms_v4/args.json` | `50a1b6566eb9c1a09571deaa87fe418d` |
| `6_models_symlinks/diffusion14d_ms_v4/dataset_config.pkl` | `702a3411adfc0edc2af88c85a07e27bf` |
| `6_models_symlinks/diffusion14d_ms_v4/model_config.pkl` | `9007636b747fc49ea898cbdae8a56a33` |
| `6_models_symlinks/diffusion14d_ms_v4/dfu_model.pkl` | `e5069de620d37bb60267fe00bf55490f` |
| `6_models_symlinks/diffusion14d_ms_v4/small_trainer_config.pkl` | `bad0a4dc4f172d3361a8f7d5bfad91b1` |
| `6_models_symlinks/diffusion14d_ms_v4/render_config.pkl` | `788224ab3c9a6ff77d09ea59d8c0693e` |
| `4_diffusion14d_train/multistage_v4.npz` | `98fdfad1bd1541c71c96ea4c672b2096` |
| `4_diffusion14d_train/multistage_v4.planner.npz` | `22c3a70c6fd6716858631aa12800234a` |

Put the 7 run files in one folder (the planner loads the folder), and put `multistage_v4.npz` and `multistage_v4.planner.npz`
at `~/g1_diffusion/data/` (or symlink them there): `dataset_config.pkl` names that absolute path, the planner reads the small
`.planner.npz` next to it (normaliser + end-state templates) and rebuilds it if the big file is newer (README pitfall 1).

---

## 2. Data: the one file the training read

`multistage_v4.npz` (5,387,492,377 bytes). Its last change was 2026-12-12 21:04, ten minutes before the run started, and it
was never rewritten, so the copy in `data_clean/` and on OneDrive is byte for byte the file the run read.

What the run's log printed when it loaded it (a retrain must print the same):
```
[G1Soccer] .../multistage_v4.npz | episodes kept 18830/18830 | paths 94150 (offsets 5) | frame_skip 5 | max_path_length 464 | windows 5948749
```
18,830 episodes (82.9 h at 50 Hz) = 9,478 dribble -> kick + 2,262 recoveries + 7,090 walk -> kick; switching distance
2 / 3 / 4 m: 6,366 / 6,200 / 6,264. Columns: README section 5.

**Which files of this folder are in it** (the build reads them; the training reads only the result):

| Role | Files |
|---|---|
| **read by the training** | `4_diffusion14d_train/multistage_v4.npz` |
| built into it: dribble -> kick | `3_dribble/b_dribble_then_kick/dk_thr234.npz`, `dk2_0.npz`, `dk2_1.npz` (good episodes) |
| built into it: recoveries | `3_dribble/c_recovery_ball_moved/bump_0.npz`, `bump_1.npz` + the `.parts` of all five (`--recover`) |
| built into it: walk -> kick | `1_kick/d_walk_joined_to_kick/g1soccer_kicks_joined_clean.npz` (the 7,090 "kick" rows) |
| earlier steps of those | `1_kick/a`, `b`, `c`, `e` (kick library), `2_walk`, `0_sources_symlinks` (README section 3) |
| made from it, for planning only | `4_diffusion14d_train/multistage_v4.planner.npz` |
| for checks only, never trained on | `4_diffusion14d_train/heldout_v4.npz` (from `3_dribble/d`), `OVERFITTING_REPORT.md` |
| **not used by this training** | `3_dribble/a_taps_only`, `5_mlp_train` (both: the MLP), `9_not_for_14d` |
| its output | `6_models_symlinks/diffusion14d_ms_v4` |

How it was built (2026-12-12, in `g1_4d_mlp/`, `K=~/g1_diffusion/data/dribble_kick`):
```
python g1_4d/build_multistage_data.py --neutral-actions --kick-approach 0.5 --recover \
    --dribble-kicks $K/dk_thr234.npz $K/dk2_0.npz $K/dk2_1.npz $K/bump_0.npz $K/bump_1.npz \
    --out ~/g1_diffusion/data/multistage_v4.npz          # --kicks defaults to g1soccer_kicks_joined_clean.npz
```
`build_multistage_data.py` was edited again on 2026-12-13 22:07, after this file was made (its helper
`g1_4d/planner_ms_desc.py`, which holds `squash`, was not: 2026-12-12 20:33). A rebuild with today's script is therefore
not guaranteed to give the same bytes: **to restore, use the stored file**, and check it with its md5.

---

## 3. Code

`args.json` records `commit = 0b923729e1845e2749824108db6ce7509dbe2851` and `git_has_uncommitted_changes = true`: the run
used commit `0b92372` plus changes that were only in the working folder. They were not saved with the run.

What is known for certain (checked 2026-12-23):
- **61 project files** are in the training's import chain (list with md5: `TRAINING_14D_code.md5`). **55 are unchanged since
  `0b92372`.**
- **6 differ** from `0b92372`. One was last changed before the run (so it is exactly as the run used it); five were edited
  again on 2026-12-13 between 21:50 and 22:07, for the overfitting tests. Those edits only add options that are off unless
  switched on, except `n_act` (below):

| File (under `comp_diffuser_release/`) | Last change | md5 today | Difference from what the run used |
|---|---|---|---|
| `diffuser/models/cd_stgl_sml_dfu/stgl_sml_diffusion_v1.py` | 12-12 11:07 | `e9f1293059b984170486e4e35f32dff3` | none (changed before the run) |
| `diffuser/ogb_task/ogb_maze_v1/ogb_stgl_sml_training_v1.py` | 12-13 21:51 | `41f2dd0a30f5e41d14c964e7b33558fc` | added `setup_options`: lr warm-up / cosine, grad clipping, SE2 augmentation, held-out probe, `save_raw`; all off by default |
| `diffuser/ogb_task/og_models/stgl_sml_dit_1d.py` | 12-13 21:50 | `561c3361e68f43652d0144dbbc969fb6` | optional dropout, off by default |
| `diffuser/ogb_task/og_models/dit_1d_utils.py` | 12-13 21:50 | `eecf11be8eb97ebf61bed4690db30b42` | dropout value passed through, 0 by default |
| `diffuser/datasets/ogb_dset/g1_soccer_dset.py` | 12-13 22:07 | `d56e9de3049a4a0ceb4eb0a1390508b3` | added `planner_file()` (the `.planner.npz`), `G1SOCCER_NORM_ONLY`, `fixed_range`, `n_act`; all off unless set |
| `config/g1_soccer/g1Soc_o14d_DiTd768_PadBuf_ts512_fs4_h128_ovlp48.py` | 12-13 21:51 | `6e6e68223de48432f8db6c8816754d59` | option switches added (off unless set), and **`n_act=1`** added to `dataset_config` |

**The one setting that differs.** Loading today's config with the run's environment variables (section 5) and comparing
all 42 training settings with the run's `args.json`: 41 are identical, `dataset_config.n_act` is `1` today and absent in
the run (= all 29 action columns). The training loss uses only the observations (`model.loss(x_clean=obs_trajs, ...)`),
never the actions, so this does not change what is learned. For an exact restore, delete the line `n_act=1,` from the
config.

Also unchanged and used: `diffuser/ogb_task/ogb_maze_v1/train_ogb_stgl_sml.py` (md5 `59b513c38fe5f640b42ace49dc444c69`).
The sbatch (`slurm/diffusion4d.sbatch`, today md5 `c1935927e864540b3e98d5220d8286c1`) has since had only its memory request
(64G -> 40G), `--no-requeue` and comments changed; the command it runs is the same.

**Code in git: commit `1c3eb9e`** (`1c3eb9ec063766ef19dbfe381513b4d336357b09`, pushed 2026-12-23) holds all 61 files exactly as
they are today. Check a checkout with `md5sum -c data_clean/TRAINING_14D_code.md5` (run in the repo root). So: code = commit
`1c3eb9e` without the line `n_act=1,` in the o14d config gives the run's settings; the code paths the run took are the same.

---

## 4. Settings (from the run's `args.json`)

| Group | Value |
|---|---|
| Plan: 14 columns of the 61 | `(0, 1, 11, 12, 3, 4, 53, 54, 58, 55, 56, 57, 59, 60)` = pelvis xy, ball xy, heading cos sin, goal xy, switching distance, walk / dribble / kick, pelvis - ball (squashed) |
| Loss weight per column | `1, 1, 1, 1, 0.05, 0.05, 0.1, 0.1, 0.02, 0.02, 0.02, 0.02, 0.3, 0.3` (`dim_loss_w`, `w_loss_type = all`) |
| Windows | horizon 128 steps at 10 Hz (12.8 s), `frame_skip 5` (the run name says fs4; the value is 5), `use_all_offsets` (5 offsets), `extra_pad 16`, `use_padding`, `max_path_length 300` |
| Episodes | `drop_fell = True`, `drop_untouched = False`; normaliser `LimitsNormalizer` |
| Diffusion | `Stgl_Sml_GauDiffusion_InvDyn_V1`, 512 diffusion steps, `predict_epsilon = False`, loss `l2_inv_v3`, overlap 48 (`len_ovlp_cd`), `tr_1side_drop_prob 0.2`, `tr_inpat_prob 0.5`, `tr_ovlp_prob 0.5`, `is_direct_train`, sampling `ddim_steps 30` |
| Network | `DiT1D_TjTi_Stgl_Cond_V1`: hidden 768, depth 16, 12 heads, mlp ratio 4, `frame_stack 4`, inpaint token 48 (const), `t_cond_type add`; start / end overlap encoders `dit_enc` 384 wide, depth 8, 6 heads; **223.54 M parameters** |
| Optimiser | AdamW, learning rate 1e-4 constant, weight decay 0, batch 128, `gradient_accumulate_every 1` |
| Averaging | EMA 0.9999, updated every step from step 0 (the checkpoints' `ema` weights are the ones used) |
| Length | 200,000 steps, `save_freq 39,999`, 5 saves |
| Off | augmentation, lr schedule, grad clipping, dropout, probe (none of the `G1SOCCER_*` options was set) |
| Seed | **none was set**: a retrain gives a model of the same kind, not the same weights |

---

## 5. Retrain it

On the cluster, from `g1_4d_mlp/` (code as in section 3, data at `~/g1_diffusion/data/multistage_v4.npz`):
```
DATA=~/g1_diffusion/data/multistage_v4.npz CONFIG=g1Soc_o14d_DiTd768_PadBuf_ts512_fs4_h128_ovlp48 \
LOGBASE=$PWD/runs/diffusion14d_ms_v4_retrain STEPS=200000 SAVES=5 sbatch slurm/diffusion4d.sbatch
```
which runs, in `comp_diffuser_release/` with the conda env `compdfu_ogb_release`:
```
WANDB_MODE=disabled G1SOCCER_DATA=~/g1_diffusion/data/multistage_v4.npz G1SOCCER_LOGBASE=<LOGBASE> \
G1SOCCER_STEPS=200000 G1SOCCER_BATCH=128 G1SOCCER_SAVES=5 \
python diffuser/ogb_task/ogb_maze_v1/train_ogb_stgl_sml.py --config config/g1_soccer/g1Soc_o14d_DiTd768_PadBuf_ts512_fs4_h128_ovlp48.py
```
Set **no other** `G1SOCCER_*` variable (`AUG`, `COSINE`, `CLIP`, `WD`, `DROPOUT`, `PROBE`, `SAVERAW`, `DIMW`, `DIMDROP`,
`RESUME`). Use a new `LOGBASE`: the same one would overwrite the checkpoints in use.

**What the original run printed** (compare a retrain with this):
- the `[G1Soccer]` line of section 2, and `Total parameters: 223.54 M`
- training loss (printed every 100 steps, noisy by about +-0.0005):

| step | 0 | 100 | 1,000 | 10,000 | 40,000 | 80,000 | 120,000 | 199,900 |
|---|---|---|---|---|---|---|---|---|
| loss | 0.0313 | 0.0064 | 0.0041 | 0.0027 | 0.0019 | 0.0015 | 0.0018 | 0.0012 |

---

## 6. Checkpoints: which file is which step

Saves happen at steps 0, 39,999, 79,998, 119,997, 159,996, 199,995, and each is labelled with the step rounded down to a
multiple of 40,000. So the save at step 39,999 also got the label 0 and **overwrote** the step-0 file:

| File | Weights after step | |
|---|---|---|
| `state_0.pt` | 39,999 (~40k) | |
| `state_40000.pt` | 79,998 (~80k) | **in use** |
| `state_80000.pt` | 119,997 (~120k) | |
| `state_120000.pt` | 159,996 (~160k) | |
| `state_160000.pt` | 199,995 (~200k) | |

**Where they are (2026-12-23).** `state_40000.pt` is on the cluster and on OneDrive. The other four (`state_0`,
`state_80000`, `state_120000`, `state_160000`, 1.8 GB each) were deleted from the run folder on the cluster on 2026-12-23
at 19:26 by the planned disk cleanup (step P5, log `~/g1_diffusion/cleanup/deleted_2026-12-23.log`), after they had been
uploaded. Since then **OneDrive holds the only copies** (My files > `G1_4d_mlp_data_clean`). Their md5s are in
`MD5SUMS.old_ckpt`; `fetch_from_cloud.sh` checks them after a download.

80k was chosen because it is better than 200k in closed loop (14-dim v4 on 96 layouts, seed 77: 58 good at 80k, 35 at
200k; `OVERFITTING_REPORT.md`). Results with the current settings: README section 1.
