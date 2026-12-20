#!/usr/bin/env bash
# Upload a filled data_clean/ folder from the cluster to cloud storage with rclone (https://rclone.org).
# The copy in use is on OneDrive (Technion Microsoft 365 account): rclone remote "onedrive", folder G1_4d_mlp_data_clean.
#
#   bash data_clean/upload_to_cloud.sh [SRC]     SRC = a filled data_clean folder (default: the folder this script is in)
#
#   REMOTE=onedrive:G1_4d_mlp_data_clean   rclone remote and folder; any rclone backend works (OneDrive, Google Drive, ...)
#   STAGE=/tmp/$USER-g1_tars               local scratch disk for the tar files (~22 GB), deleted at the end unless KEEP_STAGE=1
#   NO_OLD_CKPT=1   skip the 4 unused 14D checkpoints (state_0/80000/120000/160000.pt, 7.2 GB)
#   NO_SOURCES=1    skip OmniContact-Dataset (4.2 GB of human clips, also public on Hugging Face)
#
# Every file of MANIFEST.tsv and the models go up as they are (symlinks are followed). Each <file>.parts folder and
# OmniContact-Dataset go up as ONE tar file (70,800 small files are far too slow on cloud drives). The tars' md5s are
# written to TARS.md5 next to this script: commit that file to git afterwards. Running it again resumes: rclone skips
# files that are already there. It ends with `rclone check`: every file in the cloud is compared with the local one
# (size and the hash the service keeps: QuickXorHash on OneDrive, MD5 on Google Drive).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SRC=$(realpath "${1:-$HERE}")
REMOTE=${REMOTE:-onedrive:G1_4d_mlp_data_clean}
STAGE=${STAGE:-${TMPDIR:-/tmp}/$USER-g1_tars}
command -v rclone >/dev/null || { echo "rclone not found (README section 0)" >&2; exit 1; }
[ -f "$SRC/MANIFEST.tsv" ] && [ -f "$SRC/4_diffusion14d_train/multistage_v4.npz" ] || {
  echo "$SRC is not a filled data_clean folder (run link_data.sh first)" >&2; exit 1; }

RC=(--transfers 4 --checkers 8 --stats 2m --stats-one-line --retries 5 --low-level-retries 20
    --onedrive-chunk-size 100M --drive-chunk-size 128M)
FILTER=(--exclude '*.parts/**' --exclude '/0_sources_symlinks/**' --exclude '.git*' --exclude '/TARS.md5')
[ "${NO_OLD_CKPT:-}" = 1 ] && FILTER+=(--exclude '/6_models_symlinks/diffusion14d_ms_v4/state_{0,80000,120000,160000}.pt')

echo "== 1/4 tar the folders into $STAGE"
mkdir -p "$STAGE"
mapfile -t DIRS < <(cd "$SRC" && find . -name '*.parts' -type d -printf '%P\n' | sort)
[ "${NO_SOURCES:-}" = 1 ] || DIRS+=(0_sources_symlinks/OmniContact-Dataset)
list=$(mktemp)
for d in "${DIRS[@]}"; do
  out="$STAGE/$d.tar"
  if [ ! -f "$out" ] || [ ! -f "$out.md5" ]; then
    mkdir -p "$(dirname "$out")"
    echo "  $d.tar ($(find -L "$SRC/$d" -type f | wc -l) files)"
    # --sort/--owner/--group: the same files always give the same bytes, and no user names inside
    tar --sort=name --owner=0 --group=0 --numeric-owner -C "$(dirname "$SRC/$d")" -chf - "$(basename "$d")" \
      | tee "$out.tmp" | md5sum | cut -d' ' -f1 > "$out.md5"
    mv "$out.tmp" "$out"
  else
    echo "  done before: $d.tar"
  fi
  echo "$(cat "$out.md5")  $d.tar" >> "$list"
done
sort -k2 "$list" > "$HERE/TARS.md5"; rm -f "$list"

echo "== 2/4 files  $SRC -> $REMOTE"
rclone copy --copy-links "$SRC" "$REMOTE" "${FILTER[@]}" "${RC[@]}"

echo "== 3/4 tars   $STAGE -> $REMOTE"
rclone copy "$STAGE" "$REMOTE" --include '*.tar' "${RC[@]}"
rclone copyto "$HERE/TARS.md5" "$REMOTE/TARS.md5" "${RC[@]}"

echo "== 4/4 check every file in the cloud against the local one"
rclone check --copy-links --one-way "$SRC" "$REMOTE" "${FILTER[@]}" --checkers 8
rclone check --one-way "$STAGE" "$REMOTE" --include '*.tar' --checkers 8
rclone check --one-way "$HERE" "$REMOTE" --include '/TARS.md5'

[ "${KEEP_STAGE:-}" = 1 ] || rm -rf "$STAGE"
echo "upload complete: $REMOTE   (now commit $HERE/TARS.md5 to git)"
