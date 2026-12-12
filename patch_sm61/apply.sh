#!/usr/bin/env bash
# Apply (or check) the sm_61 patches on a colabfold-cuda checkout, at the pin in PINS.
#
#   bash patch_sm61/apply.sh --check      # only verify the patches still apply (default is to apply)
#   bash patch_sm61/apply.sh              # apply 0001 and 0003 in the repo, 0002 inside cpp/
#   bash patch_sm61/apply.sh --reverse    # undo them
#
# 0002 lives in the SUBMODULE cpp/ (paths are relative to cpp/), so it is applied there, never at the top.
# Idempotent: a patch that is already applied (or already reverted) is reported and skipped.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/.." && pwd)"
mode="apply"; reverse=""
for a in "$@"; do
  case "$a" in
    --check) mode="check" ;;
    --reverse) reverse="--reverse" ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown flag $a" >&2; exit 2 ;;
  esac
done
want_repo=$(awk '$1=="colabfold-cuda"{print $2}' "$here/PINS")
want_cpp=$(awk '$1=="colabfold-cuda-cpp"{print $2}' "$here/PINS")
have_repo=$(git -C "$root" rev-parse HEAD 2>/dev/null || echo none)
# cpp/ is a SUBMODULE: when it is not initialised, git -C cpp would walk up and report the parent's HEAD instead
have_cpp=$(git -C "$root" submodule status -- cpp 2>/dev/null | sed -n 's/^[ +-]*\([0-9a-f]\{40\}\).*/\1/p')
[ -n "$have_cpp" ] || have_cpp="not-initialised"
echo "repo HEAD  $have_repo   (pin $want_repo)"
echo "cpp  HEAD  $have_cpp   (pin $want_cpp)"
[ "$have_repo" = "$want_repo" ] || echo "WARNING: repo is not at the pinned commit - the patches may apply with fuzz or not at all"
[ "$have_cpp" = "$want_cpp" ] || echo "WARNING: cpp/ is not at the pinned commit (is the submodule initialised? git submodule update --init)"

apply_one() {          # $1 = repo dir the patch applies in, $2 = patch path, $3 = label
  local dir="$1" p="$2" label="$3"
  if git -C "$dir" apply --check $reverse "$p" 2>/dev/null; then
    if [ "$mode" = "check" ]; then echo "OK       $label would apply"; return 0; fi
    git -C "$dir" apply $reverse "$p" && { echo "$([ -n "$reverse" ] && echo reverted || echo applied) $label"; return 0; }
    echo "FAILED   $label" >&2; return 1
  fi
  if git -C "$dir" apply --check ${reverse:-} --reverse "$p" 2>/dev/null; then
    echo "skip     $label (already in the $([ -n "$reverse" ] && echo 'reverted' || echo 'applied') state)"; return 0
  fi
  echo "FAILED   $label does not apply cleanly" >&2; return 1
}

rc=0
apply_one "$root"     "$here/patches/0001-pascal-sm61-arch-compat.patch" "0001 pascal arch compat (repo)"        || rc=1
if [ -f "$root/cpp/featurise/fetch.h" ]; then
  apply_one "$root/cpp" "$here/patches/0002-hf-mirror-transport.patch" "0002 LF_HF_MIRROR (cpp/ submodule)"     || rc=1
else
  echo "FAILED   0002 needs the submodule: git submodule update --init cpp" >&2; rc=1
fi
apply_one "$root"     "$here/patches/0003-ef2-flash-stage-count.patch"  "0003 flash stage count (repo)"          || rc=1
[ "$mode" = "check" ] && echo "(check only: nothing was modified)"
exit $rc
