#!/usr/bin/env bash
# Rebuild this data_clean/ folder on the Technion cluster from the original files, without copying any data.
#
#   bash data_clean/link_data.sh [DEST]      DEST defaults to the folder this script is in
#
# Every row of MANIFEST.tsv becomes a hard link to its original_path (same bytes, no extra disk), and for rows
# with a parts_files count the <file>.parts folder becomes a folder of hard links. Where hard links are refused (from
# home into the project disk or back: "Invalid cross-device link") a symlink is made instead. The rows of
# LINKS.tsv (models, the human clips) are always symlinks.
#
#   G1_HOME=/path/to/g1_diffusion   where "~/g1_diffusion" in MANIFEST.tsv points (default: $HOME/g1_diffusion)
#   CHECK=md5                       afterwards also check every file against MD5SUMS (reads ~50 GB, a few minutes)
#
# Files that already exist in DEST are left alone. The script never deletes anything.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DEST=$(realpath -m "${1:-$HERE}")
G1_HOME=${G1_HOME:-$HOME/g1_diffusion}
[ -d "$G1_HOME/data" ] || { echo "no $G1_HOME/data: set G1_HOME to the folder that holds data/" >&2; exit 1; }

n_hard=0; n_sym=0; n_have=0; n_skip=0; n_missing=0

expand() {  # MANIFEST paths start with "~/g1_diffusion/" or are absolute
  local p=$1
  p=${p/#\~\/g1_diffusion/$G1_HOME}
  p=${p/#\~/$HOME}
  printf '%s' "$p"
}

place() {  # src dst kind(hard|sym)
  local src=$1 dst=$2 kind=$3
  if [ -e "$dst" ] || [ -L "$dst" ]; then
    if [ "$src" -ef "$dst" ]; then n_have=$((n_have + 1)); else
      echo "  already exists and differs, left alone: $dst" >&2; n_skip=$((n_skip + 1)); fi
    return 0
  fi
  if [ ! -e "$src" ]; then echo "  MISSING original: $src" >&2; n_missing=$((n_missing + 1)); return 0; fi
  mkdir -p "$(dirname "$dst")"
  if [ "$kind" = hard ] && ln "$src" "$dst" 2>/dev/null; then
    n_hard=$((n_hard + 1))
  else
    ln -s "$src" "$dst"; n_sym=$((n_sym + 1))
  fi
}

place_parts() {  # src.parts dst.parts: a folder of hard links, or one symlink if hard links are refused
  local src=$1 dst=$2
  [ -d "$src" ] || return 0
  if [ -e "$dst" ] || [ -L "$dst" ]; then
    local a b; a=$(find -L "$src" -type f | wc -l); b=$(find -L "$dst" -type f | wc -l)
    if [ "$a" = "$b" ]; then n_have=$((n_have + 1)); else
      echo "  $dst has $b of $a files, left alone" >&2; n_skip=$((n_skip + 1)); fi
    return 0
  fi
  local first; first=$(find "$src" -maxdepth 1 -type f -print -quit)
  mkdir -p "$(dirname "$dst")"
  if [ -n "$first" ] && ln "$first" "$(dirname "$dst")/.link_probe.$$" 2>/dev/null; then
    rm -f "$(dirname "$dst")/.link_probe.$$"
    cp -al "$src" "$dst"; n_hard=$((n_hard + 1))
  else
    ln -s "$src" "$dst"; n_sym=$((n_sym + 1))
  fi
}

echo "data_clean -> $DEST   (originals under $G1_HOME)"
# MANIFEST.tsv: path bytes episodes good_episodes hours parts_files original_path (empty fields kept by awk)
# Only rows with a parts_files count get their .parts folder (some originals have one that is not part of this set).
while IFS='|' read -r path nparts orig; do
  src=$(expand "$orig")
  place "$src" "$DEST/$path" hard
  if [ -n "$nparts" ]; then
    [ -d "$src.parts" ] || { echo "  MISSING original: $src.parts" >&2; n_missing=$((n_missing + 1)); continue; }
    place_parts "$src.parts" "$DEST/$path.parts"
  fi
done < <(awk -F'\t' 'NR > 1 { print $1 "|" $6 "|" $7 }' "$HERE/MANIFEST.tsv")

while IFS='|' read -r path target; do
  place "$(expand "$target")" "$DEST/$path" sym
done < <(awk -F'\t' 'NR > 1 { print $1 "|" $2 }' "$HERE/LINKS.tsv")

if [ "$DEST" != "$HERE" ]; then  # bring the docs along
  for f in README.md MANIFEST.tsv LINKS.tsv MD5SUMS MD5SUMS.old_ckpt TARS.md5 link_data.sh upload_to_drive.sh fetch_from_drive.sh; do
    [ -f "$HERE/$f" ] && cp "$HERE/$f" "$DEST/$f"
  done
fi

echo "hard links: $n_hard   symlinks: $n_sym   already there: $n_have   left alone: $n_skip   missing originals: $n_missing"

# size check against MANIFEST.tsv
bad=0
while IFS='|' read -r path bytes; do
  got=$(stat -L -c %s "$DEST/$path" 2>/dev/null || echo none)
  [ "$got" = "$bytes" ] || { echo "  SIZE $path: $got, expected $bytes" >&2; bad=$((bad + 1)); }
done < <(awk -F'\t' 'NR > 1 { print $1 "|" $2 }' "$HERE/MANIFEST.tsv")
echo "size check: $bad of $(($(wc -l < "$HERE/MANIFEST.tsv") - 1)) files differ"

if [ "${CHECK:-}" = md5 ]; then
  (cd "$DEST" && md5sum -c --quiet MD5SUMS) && echo "md5 check: all files OK"
fi
[ "$bad" = 0 ] && [ "$n_missing" = 0 ]
