#!/usr/bin/env bash
# Download data_clean/ from the cloud copy, unpack the tar files and check every file.
# The copy is on OneDrive (Technion Microsoft 365 account), folder G1_4d_mlp_data_clean (README section 0).
#
#   bash data_clean/fetch_from_cloud.sh [DEST]     DEST defaults to the folder this script is in
#
#   REMOTE=onedrive:G1_4d_mlp_data_clean   rclone remote (https://rclone.org) that can see the folder
#   RCLONE_ARGS="..."  extra rclone options
#   NO_DOWNLOAD=1      you already downloaded the folder another way (OneDrive web page): only unpack and check
#   KEEP_TARS=1        keep the .tar files after unpacking
# Needs about 70 GB free (each tar is deleted after its md5 check and unpacking).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DEST=$(realpath -m "${1:-$HERE}")
REMOTE=${REMOTE:-onedrive:G1_4d_mlp_data_clean}
mkdir -p "$DEST"

if [ "${NO_DOWNLOAD:-}" != 1 ]; then
  command -v rclone >/dev/null || { echo "rclone not found (README section 0)" >&2; exit 1; }
  # shellcheck disable=SC2086
  rclone copy "$REMOTE" "$DEST" ${RCLONE_ARGS:-} --transfers 4 --stats 2m --stats-one-line --retries 5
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
