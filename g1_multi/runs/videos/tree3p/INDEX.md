# Videos of the three-player runs (2 attackers + box keeper)

One video per run, made by `python -m g1multi.tree.render` from the saved poses (`runs/tree/<batch>/run_XXX.npz`).
Caption: what the playing robot was asked to do; second line: the tree's plan and its model's P_goal; top-left: top view.
Results and settings: PROGRESS.md 2026-12-23. `tree_box_v4_goals.mp4` = the 8 goals of the tree (v4) one after the other.

## tree_box_v4 — v4: tree, goal 1.8 m, kick from 2 m, kick-steps: 8 goals of 24

| seed | result | planner calls | video |
|---|---|---|---|
| 0 | SAVED | kick-step +0 deg -> kick / shoot aim -0.36 m thr 2 -> tap / dribble +0 deg -> tap / shoot aim +0.00 m thr 2 -> kick | [tree_box_v4/run_000.mp4](tree_box_v4/run_000.mp4) |
| 1 | SAVED | shoot aim -0.36 m thr 2 -> tap / kick-step +0 deg -> kick / shoot aim -0.36 m thr 2 -> tap / dribble +40 deg -> tap / shoot aim -0.68 m thr 2 -> tap / kick-step -30 deg -> kick | [tree_box_v4/run_001.mp4](tree_box_v4/run_001.mp4) |
| 2 | MISS | kick-step +30 deg -> kick / kick-step -30 deg -> kick / shoot aim +0.36 m thr 2 -> kick | [tree_box_v4/run_002.mp4](tree_box_v4/run_002.mp4) |
| 3 | SAVED | pass right -> kick / dribble +0 deg -> tap / shoot aim +0.36 m thr 2 -> tap | [tree_box_v4/run_003.mp4](tree_box_v4/run_003.mp4) |
| 4 | SAVED | shoot aim -0.36 m thr 2 -> tap / kick-step +0 deg -> kick / shoot aim -0.68 m thr 2 -> tap / kick-step -30 deg -> kick | [tree_box_v4/run_004.mp4](tree_box_v4/run_004.mp4) |
| 5 | SAVED | dribble +40 deg -> tap / shoot aim +0.68 m thr 2 -> tap | [tree_box_v4/run_005.mp4](tree_box_v4/run_005.mp4) |
| 6 | MISS | kick-step +30 deg -> kick / dribble +0 deg -> tap / dribble +0 deg -> tap | [tree_box_v4/run_006.mp4](tree_box_v4/run_006.mp4) |
| 7 | SAVED | kick-step +0 deg -> kick / kick-step -30 deg -> kick / shoot aim +0.00 m thr 2 -> kick | [tree_box_v4/run_007.mp4](tree_box_v4/run_007.mp4) |
| 8 | GOAL | shoot aim -0.36 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim -0.36 m thr 2 -> kick | [tree_box_v4/run_008.mp4](tree_box_v4/run_008.mp4) |
| 9 | SAVED (stopped in the keeper's area) | shoot aim -0.36 m thr 2 -> tap / kick-step +30 deg -> kick / kick-step +30 deg -> kick / shoot aim +0.36 m thr 2 -> kick | [tree_box_v4/run_009.mp4](tree_box_v4/run_009.mp4) |
| 10 | SAVED | kick-step +0 deg -> kick / shoot aim -0.36 m thr 2 -> kick / kick-step +30 deg -> kick / kick-step +30 deg -> kick / kick-step -30 deg -> kick | [tree_box_v4/run_010.mp4](tree_box_v4/run_010.mp4) |
| 11 | GOAL | shoot aim -0.36 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / dribble +0 deg -> tap | [tree_box_v4/run_011.mp4](tree_box_v4/run_011.mp4) |
| 12 | SAVED | kick-step +0 deg -> kick / shoot aim -0.36 m thr 2 -> tap / dribble +0 deg -> tap / dribble +0 deg -> tap / kick-step -30 deg -> kick / pass front -> tap | [tree_box_v4/run_012.mp4](tree_box_v4/run_012.mp4) |
| 13 | MISS | kick-step +0 deg -> kick / shoot aim -0.36 m thr 2 -> kick / kick-step +30 deg -> tap | [tree_box_v4/run_013.mp4](tree_box_v4/run_013.mp4) |
| 14 | GOAL | kick-step +30 deg -> kick / kick-step +30 deg -> kick / shoot aim +0.68 m thr 2 -> kick | [tree_box_v4/run_014.mp4](tree_box_v4/run_014.mp4) |
| 15 | SAVED (stopped in the keeper's area) | shoot aim -0.36 m thr 2 -> tap / kick-step +0 deg -> kick / shoot aim -0.68 m thr 2 -> kick | [tree_box_v4/run_015.mp4](tree_box_v4/run_015.mp4) |
| 16 | GOAL | shoot aim -0.36 m thr 2 -> tap / shoot aim -0.36 m thr 2 -> tap / dribble +0 deg -> tap / shoot aim -0.36 m thr 2 -> kick / shoot aim -0.36 m thr 2 -> kick / shoot aim -0.36 m thr 2 -> kick | [tree_box_v4/run_016.mp4](tree_box_v4/run_016.mp4) |
| 17 | SAVED (stopped in the keeper's area) | shoot aim -0.36 m thr 2 -> tap / shoot aim -0.36 m thr 2 -> tap / shoot aim -0.36 m thr 2 -> tap / shoot aim -0.36 m thr 2 -> kick | [tree_box_v4/run_017.mp4](tree_box_v4/run_017.mp4) |
| 18 | GOAL | dribble +0 deg -> tap / kick-step +30 deg -> kick / kick-step +0 deg -> kick / shoot aim -0.68 m thr 2 -> kick | [tree_box_v4/run_018.mp4](tree_box_v4/run_018.mp4) |
| 19 | SAVED | kick-step +30 deg -> kick / shoot aim -0.36 m thr 2 -> tap / shoot aim +0.68 m thr 2 -> tap / kick-step +30 deg -> kick / kick-step -30 deg -> kick / kick-step +30 deg -> kick / dribble +80 deg -> tap | [tree_box_v4/run_019.mp4](tree_box_v4/run_019.mp4) |
| 20 | SAVED | shoot aim -0.36 m thr 2 -> tap / kick-step +30 deg -> kick / shoot aim -0.68 m thr 2 -> kick | [tree_box_v4/run_020.mp4](tree_box_v4/run_020.mp4) |
| 21 | GOAL | kick-step +30 deg -> kick / kick-step -30 deg -> kick / shoot aim -0.68 m thr 2 -> kick / shoot aim -0.68 m thr 2 -> kick / kick-step -30 deg -> kick | [tree_box_v4/run_021.mp4](tree_box_v4/run_021.mp4) |
| 22 | GOAL | shoot aim -0.68 m thr 2 -> tap / kick-step +30 deg -> kick / dribble +80 deg -> tap | [tree_box_v4/run_022.mp4](tree_box_v4/run_022.mp4) |
| 23 | GOAL | kick-step +30 deg -> kick / shoot aim -0.68 m thr 2 -> tap / kick-step -30 deg -> kick | [tree_box_v4/run_023.mp4](tree_box_v4/run_023.mp4) |

## chain_box_v4 — v4: chain rule (pass, kick-steps, shot): 4 goals of 24

| seed | result | planner calls | video |
|---|---|---|---|
| 0 | SAVED (stopped in the keeper's area) | pass front -> kick / kick-step +0 deg -> kick / kick-step +0 deg -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick | [chain_box_v4/run_000.mp4](chain_box_v4/run_000.mp4) |
| 1 | GOAL | pass front -> kick / kick-step +0 deg -> kick / kick-step +0 deg -> kick | [chain_box_v4/run_001.mp4](chain_box_v4/run_001.mp4) |
| 2 | Attacker 1 fell | pass front -> kick / kick-step +0 deg -> kick | [chain_box_v4/run_002.mp4](chain_box_v4/run_002.mp4) |
| 3 | SAVED | pass front -> kick / kick-step +0 deg -> kick / kick-step +0 deg -> kick / kick-step +0 deg -> kick / shoot aim +0.00 m thr 2 -> kick | [chain_box_v4/run_003.mp4](chain_box_v4/run_003.mp4) |
| 4 | SAVED | pass front -> kick / kick-step +0 deg -> kick / kick-step +0 deg -> kick / kick-step +0 deg -> kick / shoot aim +0.00 m thr 2 -> kick | [chain_box_v4/run_004.mp4](chain_box_v4/run_004.mp4) |
| 5 | SAVED | pass front -> kick / kick-step +0 deg -> kick / shoot aim +0.00 m thr 2 -> kick | [chain_box_v4/run_005.mp4](chain_box_v4/run_005.mp4) |
| 6 | SAVED | pass front -> kick / kick-step +0 deg -> kick / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick | [chain_box_v4/run_006.mp4](chain_box_v4/run_006.mp4) |
| 7 | SAVED | pass front -> kick / kick-step +0 deg -> kick / kick-step +0 deg -> kick / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick | [chain_box_v4/run_007.mp4](chain_box_v4/run_007.mp4) |
| 8 | SAVED | pass front -> kick / kick-step +0 deg -> kick / shoot aim +0.00 m thr 2 -> kick | [chain_box_v4/run_008.mp4](chain_box_v4/run_008.mp4) |
| 9 | Attacker 2 fell | pass front -> kick / kick-step +0 deg -> kick / kick-step +0 deg -> kick / shoot aim +0.00 m thr 2 -> kick | [chain_box_v4/run_009.mp4](chain_box_v4/run_009.mp4) |
| 10 | SAVED | pass front -> kick / kick-step +0 deg -> kick / kick-step +0 deg -> kick / kick-step +0 deg -> kick / kick-step +0 deg -> kick / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick | [chain_box_v4/run_010.mp4](chain_box_v4/run_010.mp4) |
| 11 | SAVED | pass front -> kick / kick-step +0 deg -> kick / kick-step +0 deg -> kick / kick-step +0 deg -> kick / kick-step +0 deg -> kick / kick-step +0 deg -> kick / kick-step +0 deg -> kick / shoot aim +0.00 m thr 2 -> kick | [chain_box_v4/run_011.mp4](chain_box_v4/run_011.mp4) |
| 12 | SAVED (stopped in the keeper's area) | pass front -> kick / kick-step +0 deg -> kick / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick | [chain_box_v4/run_012.mp4](chain_box_v4/run_012.mp4) |
| 13 | SAVED | pass front -> kick / kick-step +0 deg -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick | [chain_box_v4/run_013.mp4](chain_box_v4/run_013.mp4) |
| 14 | SAVED (stopped in the keeper's area) | pass front -> kick / kick-step +0 deg -> kick / kick-step +0 deg -> kick / shoot aim +0.00 m thr 2 -> kick | [chain_box_v4/run_014.mp4](chain_box_v4/run_014.mp4) |
| 15 | GOAL | pass front -> kick / kick-step +0 deg -> kick / kick-step +0 deg -> kick / shoot aim +0.00 m thr 2 -> kick | [chain_box_v4/run_015.mp4](chain_box_v4/run_015.mp4) |
| 16 | Attacker 2 fell | pass front -> kick / kick-step +0 deg -> kick / kick-step +0 deg -> kick | [chain_box_v4/run_016.mp4](chain_box_v4/run_016.mp4) |
| 17 | SAVED | pass front -> kick / kick-step +0 deg -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [chain_box_v4/run_017.mp4](chain_box_v4/run_017.mp4) |
| 18 | SAVED | pass front -> kick / kick-step +0 deg -> kick / shoot aim +0.00 m thr 2 -> kick | [chain_box_v4/run_018.mp4](chain_box_v4/run_018.mp4) |
| 19 | Attacker 1 fell | pass front -> kick / kick-step +0 deg -> kick | [chain_box_v4/run_019.mp4](chain_box_v4/run_019.mp4) |
| 20 | GOAL | pass front -> kick / kick-step +0 deg -> kick / kick-step +0 deg -> kick / shoot aim +0.00 m thr 2 -> kick | [chain_box_v4/run_020.mp4](chain_box_v4/run_020.mp4) |
| 21 | GOAL | pass front -> kick / kick-step +0 deg -> kick / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick | [chain_box_v4/run_021.mp4](chain_box_v4/run_021.mp4) |
| 22 | Attacker 2 fell | pass front -> kick / kick-step +0 deg -> kick / kick-step +0 deg -> kick | [chain_box_v4/run_022.mp4](chain_box_v4/run_022.mp4) |
| 23 | SAVED | pass front -> kick / kick-step +0 deg -> kick / shoot aim +0.00 m thr 2 -> kick | [chain_box_v4/run_023.mp4](chain_box_v4/run_023.mp4) |

## rule_box_v4 — v4: rule (pass, shots): 3 goals of 24

| seed | result | planner calls | video |
|---|---|---|---|
| 0 | SAVED | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box_v4/run_000.mp4](rule_box_v4/run_000.mp4) |
| 1 | Attacker 1 fell | pass front -> kick / shoot aim +0.00 m thr 2 -> tap | [rule_box_v4/run_001.mp4](rule_box_v4/run_001.mp4) |
| 2 | SAVED | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick | [rule_box_v4/run_002.mp4](rule_box_v4/run_002.mp4) |
| 3 | SAVED | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick | [rule_box_v4/run_003.mp4](rule_box_v4/run_003.mp4) |
| 4 | MISS | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap | [rule_box_v4/run_004.mp4](rule_box_v4/run_004.mp4) |
| 5 | Attacker 2 fell | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap | [rule_box_v4/run_005.mp4](rule_box_v4/run_005.mp4) |
| 6 | Attacker 1 fell | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box_v4/run_006.mp4](rule_box_v4/run_006.mp4) |
| 7 | SAVED | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick | [rule_box_v4/run_007.mp4](rule_box_v4/run_007.mp4) |
| 8 | GOAL | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box_v4/run_008.mp4](rule_box_v4/run_008.mp4) |
| 9 | SAVED | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap | [rule_box_v4/run_009.mp4](rule_box_v4/run_009.mp4) |
| 10 | Attacker 2 fell | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap | [rule_box_v4/run_010.mp4](rule_box_v4/run_010.mp4) |
| 11 | MISS | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box_v4/run_011.mp4](rule_box_v4/run_011.mp4) |
| 12 | SAVED | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick | [rule_box_v4/run_012.mp4](rule_box_v4/run_012.mp4) |
| 13 | SAVED | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick | [rule_box_v4/run_013.mp4](rule_box_v4/run_013.mp4) |
| 14 | Attacker 1 fell | pass front -> kick / shoot aim +0.00 m thr 2 -> tap | [rule_box_v4/run_014.mp4](rule_box_v4/run_014.mp4) |
| 15 | SAVED | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick | [rule_box_v4/run_015.mp4](rule_box_v4/run_015.mp4) |
| 16 | GOAL | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box_v4/run_016.mp4](rule_box_v4/run_016.mp4) |
| 17 | SAVED | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick | [rule_box_v4/run_017.mp4](rule_box_v4/run_017.mp4) |
| 18 | GOAL | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick | [rule_box_v4/run_018.mp4](rule_box_v4/run_018.mp4) |
| 19 | SAVED | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box_v4/run_019.mp4](rule_box_v4/run_019.mp4) |
| 20 | MISS | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick | [rule_box_v4/run_020.mp4](rule_box_v4/run_020.mp4) |
| 21 | Attacker 1 fell | pass front -> kick / shoot aim +0.00 m thr 2 -> tap | [rule_box_v4/run_021.mp4](rule_box_v4/run_021.mp4) |
| 22 | SAVED | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick | [rule_box_v4/run_022.mp4](rule_box_v4/run_022.mp4) |
| 23 | MISS | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap | [rule_box_v4/run_023.mp4](rule_box_v4/run_023.mp4) |

## tree_box_v2 — v2: tree, scene goal 0.9 m: 0 goals of 24

| seed | result | planner calls | video |
|---|---|---|---|
| 0 | SAVED (stopped in the keeper's area) | dribble +0 deg -> tap / dribble +0 deg -> tap / shoot aim +0.00 m thr 4 -> kick | [tree_box_v2/run_000.mp4](tree_box_v2/run_000.mp4) |
| 1 | SAVED (stopped in the keeper's area) | dribble +0 deg -> tap / shoot aim +0.40 m thr 4 -> kick / shoot aim -0.20 m thr 2 -> kick / shoot aim +0.40 m thr 3 -> kick | [tree_box_v2/run_001.mp4](tree_box_v2/run_001.mp4) |
| 2 | SAVED (stopped in the keeper's area) | dribble +0 deg -> tap / dribble +40 deg -> tap / dribble +40 deg -> tap | [tree_box_v2/run_002.mp4](tree_box_v2/run_002.mp4) |
| 3 | SAVED (stopped in the keeper's area) | shoot aim -0.40 m thr 4 -> tap / shoot aim +0.00 m thr 4 -> kick / shoot aim +0.00 m thr 3 -> kick | [tree_box_v2/run_003.mp4](tree_box_v2/run_003.mp4) |
| 4 | SAVED (stopped in the keeper's area) | dribble +40 deg -> tap / shoot aim +0.20 m thr 4 -> kick / shoot aim +0.00 m thr 3 -> kick | [tree_box_v2/run_004.mp4](tree_box_v2/run_004.mp4) |
| 5 | SAVED | shoot aim +0.20 m thr 4 -> kick / shoot aim +0.00 m thr 3 -> kick / shoot aim -0.20 m thr 3 -> kick | [tree_box_v2/run_005.mp4](tree_box_v2/run_005.mp4) |
| 6 | Attacker 2 fell | shoot aim -0.40 m thr 4 -> kick / shoot aim +0.00 m thr 3 -> kick / dribble +40 deg -> tap | [tree_box_v2/run_006.mp4](tree_box_v2/run_006.mp4) |
| 7 | SAVED (stopped in the keeper's area) | shoot aim +0.40 m thr 4 -> kick / shoot aim +0.40 m thr 4 -> kick | [tree_box_v2/run_007.mp4](tree_box_v2/run_007.mp4) |
| 8 | SAVED (stopped in the keeper's area) | shoot aim +0.00 m thr 4 -> kick / dribble +40 deg -> tap | [tree_box_v2/run_008.mp4](tree_box_v2/run_008.mp4) |
| 9 | SAVED (stopped in the keeper's area) | shoot aim -0.20 m thr 4 -> kick / dribble +80 deg -> tap / shoot aim -0.40 m thr 4 -> kick | [tree_box_v2/run_009.mp4](tree_box_v2/run_009.mp4) |
| 10 | SAVED | shoot aim -0.20 m thr 3 -> tap / shoot aim +0.20 m thr 4 -> kick | [tree_box_v2/run_010.mp4](tree_box_v2/run_010.mp4) |
| 11 | SAVED (stopped in the keeper's area) | shoot aim +0.20 m thr 4 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick / shoot aim -0.40 m thr 4 -> kick | [tree_box_v2/run_011.mp4](tree_box_v2/run_011.mp4) |
| 12 | MISS | shoot aim -0.20 m thr 4 -> tap / shoot aim +0.40 m thr 4 -> kick / shoot aim -0.40 m thr 4 -> kick / dribble +80 deg -> tap | [tree_box_v2/run_012.mp4](tree_box_v2/run_012.mp4) |
| 13 | SAVED (stopped in the keeper's area) | pass right -> kick / shoot aim +0.20 m thr 3 -> kick / dribble +80 deg -> tap / dribble +40 deg -> tap / shoot aim -0.40 m thr 3 -> kick | [tree_box_v2/run_013.mp4](tree_box_v2/run_013.mp4) |
| 14 | SAVED | dribble +0 deg -> tap / shoot aim +0.40 m thr 3 -> tap / shoot aim +0.40 m thr 4 -> kick / dribble +0 deg -> tap | [tree_box_v2/run_014.mp4](tree_box_v2/run_014.mp4) |
| 15 | SAVED (stopped in the keeper's area) | shoot aim +0.20 m thr 3 -> tap / shoot aim -0.40 m thr 4 -> kick / shoot aim +0.20 m thr 3 -> kick | [tree_box_v2/run_015.mp4](tree_box_v2/run_015.mp4) |
| 16 | SAVED (stopped in the keeper's area) | dribble +0 deg -> tap / dribble +0 deg -> tap / dribble -40 deg -> tap / dribble +40 deg -> tap | [tree_box_v2/run_016.mp4](tree_box_v2/run_016.mp4) |
| 17 | SAVED | shoot aim +0.20 m thr 4 -> kick / shoot aim -0.20 m thr 4 -> kick / pass left -> kick / shoot aim -0.20 m thr 3 -> tap / shoot aim -0.20 m thr 4 -> kick / shoot aim +0.00 m thr 2 -> kick / shoot aim -0.20 m thr 4 -> kick | [tree_box_v2/run_017.mp4](tree_box_v2/run_017.mp4) |
| 18 | SAVED (stopped in the keeper's area) | pass right -> kick / shoot aim -0.40 m thr 3 -> kick / dribble +40 deg -> tap / dribble +40 deg -> tap | [tree_box_v2/run_018.mp4](tree_box_v2/run_018.mp4) |
| 19 | MISS | shoot aim -0.40 m thr 4 -> kick / shoot aim -0.40 m thr 3 -> tap / shoot aim -0.20 m thr 3 -> kick / shoot aim -0.20 m thr 3 -> kick | [tree_box_v2/run_019.mp4](tree_box_v2/run_019.mp4) |
| 20 | MISS | shoot aim +0.40 m thr 3 -> tap / shoot aim +0.00 m thr 4 -> kick / shoot aim -0.20 m thr 4 -> kick / shoot aim -0.20 m thr 3 -> kick | [tree_box_v2/run_020.mp4](tree_box_v2/run_020.mp4) |
| 21 | SAVED (stopped in the keeper's area) | shoot aim +0.40 m thr 4 -> kick / dribble +40 deg -> tap / shoot aim -0.40 m thr 2 -> kick | [tree_box_v2/run_021.mp4](tree_box_v2/run_021.mp4) |
| 22 | SAVED | pass right -> kick / dribble +40 deg -> tap / dribble +80 deg -> tap / shoot aim +0.40 m thr 3 -> kick | [tree_box_v2/run_022.mp4](tree_box_v2/run_022.mp4) |
| 23 | MISS | shoot aim -0.40 m thr 4 -> kick / shoot aim -0.20 m thr 3 -> kick / pass left -> tap | [tree_box_v2/run_023.mp4](tree_box_v2/run_023.mp4) |

## rule_box_v2 — v2: rule, scene goal 0.9 m: 0 goals of 24

| seed | result | planner calls | video |
|---|---|---|---|
| 0 | Attacker 1 fell | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap | [rule_box_v2/run_000.mp4](rule_box_v2/run_000.mp4) |
| 1 | SAVED (stopped in the keeper's area) | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap | [rule_box_v2/run_001.mp4](rule_box_v2/run_001.mp4) |
| 2 | SAVED (stopped in the keeper's area) | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap | [rule_box_v2/run_002.mp4](rule_box_v2/run_002.mp4) |
| 3 | MISS | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap | [rule_box_v2/run_003.mp4](rule_box_v2/run_003.mp4) |
| 4 | MISS | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick | [rule_box_v2/run_004.mp4](rule_box_v2/run_004.mp4) |
| 5 | MISS | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap | [rule_box_v2/run_005.mp4](rule_box_v2/run_005.mp4) |
| 6 | SAVED | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap | [rule_box_v2/run_006.mp4](rule_box_v2/run_006.mp4) |
| 7 | SAVED (stopped in the keeper's area) | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick | [rule_box_v2/run_007.mp4](rule_box_v2/run_007.mp4) |
| 8 | SAVED | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box_v2/run_008.mp4](rule_box_v2/run_008.mp4) |
| 9 | Attacker 1 fell | pass front -> kick / shoot aim +0.00 m thr 2 -> tap | [rule_box_v2/run_009.mp4](rule_box_v2/run_009.mp4) |
| 10 | Attacker 2 fell | pass front -> kick / shoot aim +0.00 m thr 2 -> tap | [rule_box_v2/run_010.mp4](rule_box_v2/run_010.mp4) |
| 11 | SAVED (stopped in the keeper's area) | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box_v2/run_011.mp4](rule_box_v2/run_011.mp4) |
| 12 | SAVED | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box_v2/run_012.mp4](rule_box_v2/run_012.mp4) |
| 13 | SAVED (stopped in the keeper's area) | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick | [rule_box_v2/run_013.mp4](rule_box_v2/run_013.mp4) |
| 14 | SAVED | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box_v2/run_014.mp4](rule_box_v2/run_014.mp4) |
| 15 | SAVED (stopped in the keeper's area) | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box_v2/run_015.mp4](rule_box_v2/run_015.mp4) |
| 16 | SAVED (stopped in the keeper's area) | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box_v2/run_016.mp4](rule_box_v2/run_016.mp4) |
| 17 | SAVED (stopped in the keeper's area) | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick | [rule_box_v2/run_017.mp4](rule_box_v2/run_017.mp4) |
| 18 | MISS | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap | [rule_box_v2/run_018.mp4](rule_box_v2/run_018.mp4) |
| 19 | Attacker 2 fell | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap | [rule_box_v2/run_019.mp4](rule_box_v2/run_019.mp4) |
| 20 | Attacker 2 fell | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap | [rule_box_v2/run_020.mp4](rule_box_v2/run_020.mp4) |
| 21 | SAVED | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box_v2/run_021.mp4](rule_box_v2/run_021.mp4) |
| 22 | SAVED (stopped in the keeper's area) | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box_v2/run_022.mp4](rule_box_v2/run_022.mp4) |
| 23 | SAVED | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box_v2/run_023.mp4](rule_box_v2/run_023.mp4) |

## tree_box — v1: tree, scene goal 0.9 m: 2 goals of 24

| seed | result | planner calls | video |
|---|---|---|---|
| 0 | SAVED | shoot aim +0.00 m thr 4 -> kick / shoot aim -0.20 m thr 4 -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 4 -> kick / dribble +40 deg -> tap | [tree_box/run_000.mp4](tree_box/run_000.mp4) |
| 1 | SAVED | shoot aim +0.00 m thr 4 -> kick / shoot aim +0.20 m thr 3 -> kick / shoot aim -0.20 m thr 4 -> kick | [tree_box/run_001.mp4](tree_box/run_001.mp4) |
| 2 | SAVED | shoot aim +0.20 m thr 3 -> tap / shoot aim -0.20 m thr 4 -> kick / shoot aim +0.00 m thr 4 -> kick / shoot aim -0.40 m thr 4 -> kick | [tree_box/run_002.mp4](tree_box/run_002.mp4) |
| 3 | SAVED | shoot aim +0.40 m thr 4 -> tap / shoot aim -0.20 m thr 4 -> kick / shoot aim +0.40 m thr 3 -> kick | [tree_box/run_003.mp4](tree_box/run_003.mp4) |
| 4 | SAVED | shoot aim -0.40 m thr 4 -> kick / shoot aim +0.40 m thr 4 -> kick / shoot aim +0.00 m thr 4 -> kick | [tree_box/run_004.mp4](tree_box/run_004.mp4) |
| 5 | SAVED | shoot aim +0.00 m thr 4 -> kick / shoot aim -0.40 m thr 4 -> kick / shoot aim -0.20 m thr 3 -> kick / dribble -80 deg -> tap | [tree_box/run_005.mp4](tree_box/run_005.mp4) |
| 6 | GOAL | shoot aim +0.40 m thr 4 -> kick / shoot aim +0.20 m thr 4 -> kick / shoot aim -0.20 m thr 3 -> kick | [tree_box/run_006.mp4](tree_box/run_006.mp4) |
| 7 | SAVED | shoot aim +0.40 m thr 4 -> kick / shoot aim +0.00 m thr 4 -> kick / shoot aim +0.40 m thr 3 -> kick | [tree_box/run_007.mp4](tree_box/run_007.mp4) |
| 8 | SAVED | shoot aim +0.20 m thr 4 -> kick / shoot aim -0.40 m thr 4 -> kick / shoot aim +0.00 m thr 4 -> kick | [tree_box/run_008.mp4](tree_box/run_008.mp4) |
| 9 | SAVED | shoot aim -0.20 m thr 4 -> kick / shoot aim -0.40 m thr 4 -> kick / dribble +40 deg -> tap / shoot aim +0.20 m thr 4 -> kick | [tree_box/run_009.mp4](tree_box/run_009.mp4) |
| 10 | Attacker 1 fell | shoot aim -0.20 m thr 3 -> tap / shoot aim +0.00 m thr 4 -> kick / shoot aim -0.20 m thr 3 -> kick / pass left -> kick / shoot aim +0.20 m thr 2 -> kick | [tree_box/run_010.mp4](tree_box/run_010.mp4) |
| 11 | SAVED | shoot aim +0.20 m thr 4 -> tap / shoot aim -0.20 m thr 4 -> kick / dribble +0 deg -> tap / shoot aim +0.40 m thr 4 -> kick / shoot aim +0.20 m thr 3 -> kick | [tree_box/run_011.mp4](tree_box/run_011.mp4) |
| 12 | SAVED | shoot aim +0.20 m thr 4 -> kick / shoot aim +0.20 m thr 3 -> kick / shoot aim -0.40 m thr 2 -> kick | [tree_box/run_012.mp4](tree_box/run_012.mp4) |
| 13 | GOAL | shoot aim +0.00 m thr 3 -> tap / shoot aim +0.40 m thr 4 -> kick / shoot aim +0.20 m thr 3 -> kick / shoot aim -0.20 m thr 2 -> kick | [tree_box/run_013.mp4](tree_box/run_013.mp4) |
| 14 | SAVED | shoot aim +0.40 m thr 4 -> kick / shoot aim -0.20 m thr 3 -> kick / shoot aim +0.20 m thr 4 -> kick / shoot aim +0.40 m thr 4 -> kick | [tree_box/run_014.mp4](tree_box/run_014.mp4) |
| 15 | MISS | shoot aim -0.40 m thr 3 -> tap / shoot aim +0.20 m thr 4 -> kick / shoot aim -0.40 m thr 3 -> kick / shoot aim +0.00 m thr 3 -> kick / shoot aim -0.20 m thr 3 -> kick / dribble +80 deg -> tap | [tree_box/run_015.mp4](tree_box/run_015.mp4) |
| 16 | SAVED | shoot aim +0.00 m thr 4 -> kick / shoot aim -0.40 m thr 4 -> kick / shoot aim -0.20 m thr 2 -> kick | [tree_box/run_016.mp4](tree_box/run_016.mp4) |
| 17 | MISS | shoot aim +0.40 m thr 4 -> kick / shoot aim +0.20 m thr 4 -> kick / shoot aim -0.20 m thr 3 -> kick / dribble +0 deg -> tap | [tree_box/run_017.mp4](tree_box/run_017.mp4) |
| 18 | SAVED | pass right -> kick / shoot aim +0.00 m thr 3 -> kick / shoot aim +0.40 m thr 4 -> kick / shoot aim +0.00 m thr 2 -> kick | [tree_box/run_018.mp4](tree_box/run_018.mp4) |
| 19 | SAVED | shoot aim -0.40 m thr 4 -> kick / shoot aim +0.20 m thr 4 -> kick / shoot aim +0.20 m thr 3 -> kick / shoot aim -0.20 m thr 3 -> kick | [tree_box/run_019.mp4](tree_box/run_019.mp4) |
| 20 | SAVED | shoot aim +0.40 m thr 3 -> tap / shoot aim +0.20 m thr 4 -> kick / shoot aim -0.40 m thr 3 -> kick / dribble +80 deg -> tap | [tree_box/run_020.mp4](tree_box/run_020.mp4) |
| 21 | SAVED | shoot aim +0.40 m thr 4 -> kick / shoot aim +0.40 m thr 3 -> kick / shoot aim -0.20 m thr 4 -> kick / shoot aim -0.20 m thr 4 -> kick | [tree_box/run_021.mp4](tree_box/run_021.mp4) |
| 22 | SAVED | shoot aim -0.20 m thr 4 -> kick / shoot aim -0.20 m thr 3 -> kick / dribble +40 deg -> tap / shoot aim +0.00 m thr 2 -> kick | [tree_box/run_022.mp4](tree_box/run_022.mp4) |
| 23 | MISS | shoot aim +0.40 m thr 3 -> tap / shoot aim -0.40 m thr 4 -> kick / shoot aim -0.40 m thr 4 -> kick | [tree_box/run_023.mp4](tree_box/run_023.mp4) |

## rule_box — v1: rule, scene goal 0.9 m: 1 goals of 24

| seed | result | planner calls | video |
|---|---|---|---|
| 0 | SAVED | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box/run_000.mp4](rule_box/run_000.mp4) |
| 1 | SAVED | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box/run_001.mp4](rule_box/run_001.mp4) |
| 2 | MISS | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box/run_002.mp4](rule_box/run_002.mp4) |
| 3 | Attacker 2 fell | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap | [rule_box/run_003.mp4](rule_box/run_003.mp4) |
| 4 | SAVED | pass front -> kick / shoot aim +0.00 m thr 2 -> tap | [rule_box/run_004.mp4](rule_box/run_004.mp4) |
| 5 | SAVED | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box/run_005.mp4](rule_box/run_005.mp4) |
| 6 | MISS | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap | [rule_box/run_006.mp4](rule_box/run_006.mp4) |
| 7 | MISS | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick | [rule_box/run_007.mp4](rule_box/run_007.mp4) |
| 8 | SAVED | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick | [rule_box/run_008.mp4](rule_box/run_008.mp4) |
| 9 | SAVED | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box/run_009.mp4](rule_box/run_009.mp4) |
| 10 | MISS | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box/run_010.mp4](rule_box/run_010.mp4) |
| 11 | GOAL | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick | [rule_box/run_011.mp4](rule_box/run_011.mp4) |
| 12 | SAVED | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap | [rule_box/run_012.mp4](rule_box/run_012.mp4) |
| 13 | MISS | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap | [rule_box/run_013.mp4](rule_box/run_013.mp4) |
| 14 | MISS | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box/run_014.mp4](rule_box/run_014.mp4) |
| 15 | MISS | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box/run_015.mp4](rule_box/run_015.mp4) |
| 16 | Attacker 2 fell | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box/run_016.mp4](rule_box/run_016.mp4) |
| 17 | MISS | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box/run_017.mp4](rule_box/run_017.mp4) |
| 18 | SAVED | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box/run_018.mp4](rule_box/run_018.mp4) |
| 19 | SAVED | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box/run_019.mp4](rule_box/run_019.mp4) |
| 20 | MISS | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick | [rule_box/run_020.mp4](rule_box/run_020.mp4) |
| 21 | MISS | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap | [rule_box/run_021.mp4](rule_box/run_021.mp4) |
| 22 | MISS | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick | [rule_box/run_022.mp4](rule_box/run_022.mp4) |
| 23 | MISS | pass front -> kick / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> tap / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick / shoot aim +0.00 m thr 2 -> kick | [rule_box/run_023.mp4](rule_box/run_023.mp4) |
