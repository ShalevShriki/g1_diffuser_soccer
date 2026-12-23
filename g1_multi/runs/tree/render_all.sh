#!/bin/bash
# render every run_*.npz of the given batch folders to runs/videos/tree3p/<batch>/run_XXX.mp4 (6 at a time)
source /home/projects/crml-prj10844/miniforge3/etc/profile.d/conda.sh; conda activate omnicontact
export MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1
cd /home/projects/crml-prj10844/g1_multi
for b in "$@"; do mkdir -p runs/videos/tree3p/$(basename $b); done
for b in "$@"; do for f in $b/run_*.npz; do echo "$f runs/videos/tree3p/$(basename $b)/$(basename ${f%.npz}).mp4"; done; done | \
  xargs -P 6 -n 2 sh -c 'python -m g1multi.tree.render "$0" --out "$1" 2>&1 | grep "tree.render"'
