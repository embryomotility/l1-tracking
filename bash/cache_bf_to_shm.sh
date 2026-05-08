#!/usr/bin/env bash
# cache_bf_to_shm.sh — Copy bf_pointer data to /dev/shm for fast local reads.
#
# Usage:
#   cache_bf_to_shm.sh -d <data_dir> [--jobs N]
#   cache_bf_to_shm.sh -d <data_dir> --rm
#
# Normal mode: copies the bf_pointer target to /dev/shm, saves the original
# symlink as .hold_bf_pointer, and points bf_pointer at the /dev/shm copy.
#
# --rm mode: deletes the /dev/shm copy and restores the original bf_pointer.
#
# The /dev/shm directory name is derived from an MD5 hash of the resolved
# source path, so two different data_dirs never share the same cache slot.

set -euo pipefail

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
die() { echo "ERROR: $*" >&2; exit 1; }
info() { echo "[cache_bf_to_shm] $*"; }

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
mode="cache"
jobs=0      # 0 = auto: one worker per file
data_dir=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --rm)     mode="rm";          shift ;;
        --jobs)   jobs="$2";          shift 2 ;;
        --jobs=*) jobs="${1#*=}";     shift ;;
        -d)       data_dir="$2";      shift 2 ;;
        -d*)      data_dir="${1#-d}"; shift ;;
        -h|--help)
            sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'
            exit 0 ;;
        -*) die "Unknown flag: $1" ;;
        *)  die "Unexpected argument: $1 (use -d <data_dir>)" ;;
    esac
done

[[ -n "$data_dir" ]] || die "-d <data_dir> is required"

data_dir=$(realpath "$data_dir")
[[ -d "$data_dir" ]] || die "data_dir does not exist: $data_dir"

bf_link="$data_dir/bf_pointer"
hold_link="$data_dir/.hold_bf_pointer"

# ---------------------------------------------------------------------------
# --rm mode: restore original symlink and free /dev/shm
# ---------------------------------------------------------------------------
if [[ "$mode" == "rm" ]]; then
    [[ -e "$hold_link" || -L "$hold_link" ]] \
        || die ".hold_bf_pointer not found in $data_dir — nothing to restore"

    if [[ -L "$bf_link" ]]; then
        shm_dest=$(readlink "$bf_link")
        if [[ "$shm_dest" == /dev/shm/* ]]; then
            info "Removing /dev/shm cache: $shm_dest"
            rm -rf "$shm_dest"
        else
            info "WARNING: bf_pointer does not point into /dev/shm (got: $shm_dest) — skipping delete"
        fi
        rm "$bf_link"
    else
        info "WARNING: bf_pointer is not a symlink — skipping delete step"
    fi

    mv "$hold_link" "$bf_link"
    info "Restored: $bf_link → $(readlink -f "$bf_link")"
    exit 0
fi

# ---------------------------------------------------------------------------
# Cache mode: copy to /dev/shm and redirect bf_pointer
# ---------------------------------------------------------------------------
[[ -e "$bf_link" || -L "$bf_link" ]] \
    || die "bf_pointer not found in $data_dir"

if [[ -e "$hold_link" || -L "$hold_link" ]]; then
    die ".hold_bf_pointer already exists in $data_dir — run with --rm first to reset"
fi

real_target=$(readlink -f "$bf_link")
[[ -d "$real_target" ]] || die "Resolved bf_pointer target is not a directory: $real_target"

path_hash=$(echo -n "$real_target" | md5sum | cut -c1-8)
shm_dest="/dev/shm/bf_cache_${path_hash}"

# Guard: /dev/shm slot exists but we have no hold file → another session owns it
if [[ -d "$shm_dest" ]]; then
    die "/dev/shm slot already in use: $shm_dest\n  (If this is stale, remove it manually with: rm -rf $shm_dest)"
fi

info "Source : $real_target"
info "Dest   : $shm_dest"
info "Jobs   : $jobs"

mkdir -p "$shm_dest"

# Build file list once; used for job count and copy loop.
mapfile -t src_files < <(find "$real_target" -maxdepth 1 -type f)
n_files=${#src_files[@]}

# Default jobs = one per file (maximises parallel network streams).
[[ "$jobs" -eq 0 ]] && jobs=$n_files

# Parallel copy with GNU parallel (--bar shows per-file progress).
# Uses dd with a 64 MB block size — much faster than cp over high-latency NFS/SMB.
# Fall back to rsync --info=progress2 (byte-level progress) if parallel is absent.
if command -v parallel &>/dev/null; then
    info "Copying $n_files file(s) with $jobs parallel workers (dd bs=64M) ..."
    printf '%s\n' "${src_files[@]}" \
        | parallel --bar -j"$jobs" \
            'dd if={} of="'"$shm_dest"'"/$(basename {}) bs=64M status=none'
elif command -v rsync &>/dev/null; then
    info "GNU parallel not found — using rsync (byte-level progress)"
    rsync -ah --no-perms --no-times --info=progress2 "$real_target/" "$shm_dest/"
else
    info "WARNING: neither parallel nor rsync found — falling back to cp (no progress)"
    cp -r "$real_target/." "$shm_dest/"
fi

copied=$(du -sh "$shm_dest" 2>/dev/null | cut -f1)
info "Copied $copied to $shm_dest"

# Swap symlink
mv "$bf_link" "$hold_link"
ln -s "$shm_dest" "$bf_link"

info "bf_pointer now → $shm_dest"
info "Original saved as .hold_bf_pointer"
info "To restore: bash $0 --rm $data_dir"
