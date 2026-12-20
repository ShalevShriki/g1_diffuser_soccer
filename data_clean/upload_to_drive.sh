#!/usr/bin/env bash
# Upload a filled data_clean/ folder from the cluster to Google Drive with rclone (https://rclone.org).
#
#   bash data_clean/upload_to_drive.sh [SRC]     SRC = a filled data_clean folder (default: the folder this script is in)
#
# Needs an rclone remote for Google Drive, made once with `rclone config` (README section 0).
#   REMOTE=gdrive:G1_4d_mlp_data_clean   where on Drive (default)
#   ALL_CKPT=1     also upload the 4 unused 14D checkpoints (state_0/80000/120000/160000.pt, 7.2 GB)
#   NO_SOURCES=1   skip OmniContact-Dataset (4 GB of human clips, also public on Hugging Face)
#
# What goes up: every file of MANIFEST.tsv and the models, as they are (symlinks are followed), and each
# <file>.parts folder plus OmniContact-Dataset as ONE tar file (70,800 small files are far too slow on Drive).
# The tars are streamed: no extra disk is used. Their md5 is written to TARS.md5 next to this script; commit
# that file to git afterwards. Run it again after a break: finished tars are skipped, rclone skips equal files.
# Ends with an md5 check of everything on Drive against the local files.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SRC=$(realpath "${1:-$HERE}")
REMOTE=${REMOTE:-gdrive:G1_4d_mlp_data_clean}
command -v rclone >/dev/null || { echo "rclone not found (README section 0)" >&2; exit 1; }
[ -f "$SRC/MANIFEST.tsv" ] && [ -f "$SRC/4_diffusion14d_train/multistage_v4.npz" ] || {
  echo "$SRC is not a filled data_clean folder (run link_data.sh first)" >&2; exit 1; }

RC=(--drive-chunk-size 128M --stats 2m --stats-one-line --retries 5 --low-level-retries 20)
FILTER=(--exclude '*.parts/**' --exclude '/0_sources_symlinks/**' --exclude '.git*' --exclude '/TARS.md5')
[ "${ALL_CKPT:-}" = 1 ] || FILTER+=(--exclude '/6_models_symlinks/diffusion14d_ms_v4/state_{0,80000,120000,160000}.pt')

echo "== 1/3 files  $SRC -> $REMOTE"
rclone copy --copy-links "$SRC" "$REMOTE" "${FILTER[@]}" --transfers 4 "${RC[@]}"

echo "== 2/3 tar folders"
TARS="$HERE/TARS.md5"; touch "$TARS"
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
mapfile -t DIRS < <(cd "$SRC" && find . -name '*.parts' -type d -printf '%P\n' | sort)
[ "${NO_SOURCES:-}" = 1 ] || DIRS+=(0_sources_symlinks/OmniContact-Dataset)
for d in "${DIRS[@]}"; do
  want=$(awk -v p="$d.tar" '$2 == p { print $1 }' "$TARS")
  if [ -n "$want" ]; then
    have=$(rclone md5sum "$REMOTE/$d.tar" 2>/dev/null | cut -d' ' -f1 || true)
    if [ "$have" = "$want" ]; then echo "  done before: $d.tar"; continue; fi
  fi
  echo "  $d.tar ($(find -L "$SRC/$d" -type f | wc -l) files)"
  mkfifo "$work/fifo"
  md5sum < "$work/fifo" | cut -d' ' -f1 > "$work/md5" &
  # --sort/--owner/--group: the same files always give the same tar bytes, and no user names inside
  tar --sort=name --owner=0 --group=0 --numeric-owner -C "$(dirname "$SRC/$d")" -chf - "$(basename "$d")" \
    | tee "$work/fifo" | rclone rcat "$REMOTE/$d.tar" "${RC[@]}"
  wait
  rm -f "$work/fifo"
  md5=$(cat "$work/md5")
  have=$(rclone md5sum "$REMOTE/$d.tar" | cut -d' ' -f1)
  [ "$have" = "$md5" ] || { echo "  md5 on Drive ($have) != sent ($md5): $d.tar" >&2; exit 1; }
  { grep -v "  $d.tar\$" "$TARS" || true; echo "$md5  $d.tar"; } | sort -k2 > "$work/tars" && cp "$work/tars" "$TARS"
done
rclone copyto "$TARS" "$REMOTE/TARS.md5" "${RC[@]}"

echo "== 3/3 md5 check of every file on Drive"
rclone check --copy-links --one-way "$SRC" "$REMOTE" "${FILTER[@]}" --checkers 8
echo "upload complete: $REMOTE   (now commit $TARS to git)"
