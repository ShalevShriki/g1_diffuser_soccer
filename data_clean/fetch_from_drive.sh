#!/usr/bin/env bash
# Download data_clean/ from Google Drive, unpack the tar files and check every file.
#
#   bash data_clean/fetch_from_drive.sh [DEST]     DEST defaults to the folder this script is in
#
# Needs rclone (https://rclone.org) with a Google Drive remote that can see the folder (README section 0).
#   REMOTE=gdrive:G1_4d_mlp_data_clean   the Drive folder (default)
#   SHARED=1         the folder was shared with you and is not in your own Drive (adds --drive-shared-with-me)
#   NO_DOWNLOAD=1    you already downloaded the folder some other way (Drive web page): only unpack and check
#   KEEP_TARS=1      keep the .tar files after unpacking
# Needs about 60 GB free while unpacking (the tars are deleted one by one after their md5 check).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DEST=$(realpath -m "${1:-$HERE}")
REMOTE=${REMOTE:-gdrive:G1_4d_mlp_data_clean}
mkdir -p "$DEST"

if [ "${NO_DOWNLOAD:-}" != 1 ]; then
  command -v rclone >/dev/null || { echo "rclone not found (README section 0)" >&2; exit 1; }
  extra=(); [ "${SHARED:-}" = 1 ] && extra=(--drive-shared-with-me)
  rclone copy "$REMOTE" "$DEST" "${extra[@]}" --transfers 4 --stats 2m --stats-one-line --retries 5
fi
cd "$DEST"

echo "== unpack"
[ -f TARS.md5 ] || { echo "no TARS.md5 in $DEST" >&2; exit 1; }
while read -r md5 tarf; do
  dir=${tarf%.tar}
  if [ ! -f "$tarf" ]; then
    [ -d "$dir" ] && { echo "  already unpacked: $dir"; continue; }
    echo "  MISSING: $tarf" >&2; exit 1
  fi
  echo "$md5  $tarf" | md5sum -c --quiet - || { echo "  bad download: $tarf" >&2; exit 1; }
  tar -C "$(dirname "$tarf")" -xf "$tarf"
  [ "${KEEP_TARS:-}" = 1 ] || rm -f "$tarf"
  echo "  $dir"
done < TARS.md5

echo "== md5 check"
md5sum -c --quiet MD5SUMS && echo "  all $(wc -l < MD5SUMS) files OK"
if [ -f MD5SUMS.old_ckpt ] && [ -f "$(awk 'NR == 1 { print $2 }' MD5SUMS.old_ckpt)" ]; then
  md5sum -c --quiet MD5SUMS.old_ckpt && echo "  the 4 unused checkpoints OK"
fi
echo "done: $DEST.  The 14D checkpoint opens ~/g1_diffusion/data/multistage_v4.npz (+ .planner.npz) by absolute path:"
echo "      put a symlink there to 4_diffusion14d_train/ (README pitfall 1)."
