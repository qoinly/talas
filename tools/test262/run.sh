#!/usr/bin/env bash
# Run the test262 runner capped, in N parallel shards, so one runaway test is a
# recorded FAIL with its reason instead of a machine out of memory.
#
#   tools/test262/run.sh RUNNER TEST262_ROOT OUTDIR [JOBS]
#
# RUNNER is the built runner (zig build test262 installs zig-out/bin/test262).
# Each shard is one process under an address-space limit (AS_LIMIT_MB, default
# 4096); inside it every test runs under the engine heap budget and the runner's
# allocation cap (MEM_CAP_MB, default 1024) and a wall-clock watchdog (TIMEOUT_S,
# default 60). The whole run sits in a systemd user scope with MemoryMax
# (SCOPE_MEM_MAX, default 16G) when systemd-run is there (SCOPE=0 to skip).
#
# A shard that dies inside a test (the watchdog, a signal) is restarted after
# that test, which is recorded as `T F <path>` plus `X <reason> <path>`.
#
# OUTDIR gets: T.txt (one `T P|F|S path` per test, sorted by path), caps.txt (the
# tests that hit a cap or died: `C oom`, `X timeout`, `X exit:<code>`),
# summary.txt, and per shard: shard-I.err (R/T/C/X lines) and shard-I.out (the
# runner's reports, one per segment).
set -u

if [ $# -lt 3 ]; then
  echo "usage: $0 RUNNER TEST262_ROOT OUTDIR [JOBS]" >&2
  exit 2
fi
runner=$(realpath "$1")
root=$(realpath "$2")
outdir=$3
jobs=${4:-4}
mem_cap_mb=${MEM_CAP_MB:-1024}
timeout_s=${TIMEOUT_S:-60}
as_limit_mb=${AS_LIMIT_MB:-4096}

if [ "${SCOPE:-1}" = 1 ] && [ -z "${T262_IN_SCOPE:-}" ] && command -v systemd-run >/dev/null; then
  exec systemd-run --user --scope --quiet -p MemoryMax="${SCOPE_MEM_MAX:-16G}" \
    --setenv=T262_IN_SCOPE=1 env T262_IN_SCOPE=1 "$0" "$runner" "$root" "$outdir" "$jobs"
fi

if ! command -v prlimit >/dev/null; then
  echo "$0: prlimit (util-linux) is required for the per-shard memory limit" >&2
  exit 2
fi

mkdir -p "$outdir"
outdir=$(realpath "$outdir")
# Results are appended per shard: an OUTDIR from an earlier run would mix the two.
if compgen -G "$outdir/shard-*.err" >/dev/null || [ -e "$outdir/T.txt" ]; then
  echo "$0: $outdir already holds a run's results; give a new OUTDIR" >&2
  exit 2
fi

run_shard() {
  local i=$1 err="$outdir/shard-$i.err" out="$outdir/shard-$i.out"
  : > "$err"
  : > "$out"
  local resume=() code last
  while true; do
    prlimit --as=$((as_limit_mb * 1024 * 1024)) "$runner" "$root" --shard "$i/$jobs" \
      --mem-cap-mb "$mem_cap_mb" --timeout-s "$timeout_s" "${resume[@]}" >>"$out" 2>>"$err"
    code=$?
    [ $code -eq 0 ] && return 0
    if [ $code -eq 4 ]; then
      echo "shard $i: the resume point was not found; stopping this shard" >&2
      return 1
    fi
    # The last test named but not finished is the one the shard died in.
    last=$(grep -E '^(R|T [PFS]) ' "$err" | tail -1)
    if [ "${last:0:2}" != "R " ]; then
      echo "shard $i: exit $code outside a test" >&2
      return 1
    fi
    last=${last:2}
    if [ $code -eq 3 ]; then
      grep -qxF "X timeout $last" "$err" || echo "X timeout $last" >>"$err"
    else
      echo "X exit:$code $last" >>"$err"
    fi
    echo "T F $last" >>"$err"
    resume=(--resume-after "$last")
  done
}

pids=()
for ((i = 0; i < jobs; i++)); do
  run_shard "$i" &
  pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done

cat "$outdir"/shard-*.err | grep -E '^T [PFS] ' | sort -k3 >"$outdir/T.txt"
cat "$outdir"/shard-*.err | grep -E '^(C|X) ' | sort -k3 >"$outdir/caps.txt"
{
  for v in P F S; do
    printf '%s %d\n' "$v" "$(grep -c "^T $v " "$outdir/T.txt")"
  done
  printf 'caps %d\n' "$(wc -l <"$outdir/caps.txt")"
} | awk '{n[$1]=$2} END {printf "PASSED=%d FAILED=%d SKIPPED=%d capped=%d\n", n["P"], n["F"], n["S"], n["caps"]}' \
  >"$outdir/summary.txt"
cat "$outdir/summary.txt"
exit $status
