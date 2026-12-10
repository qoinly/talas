#!/usr/bin/env bash
# Build the corpus runner for both backends, run both over a scripts directory and report
# where they differ.   tools/corpus/run.sh [SCRIPTS_DIR] [OUTDIR]
set -u
here=$(cd "$(dirname "$0")" && pwd)
# With no SCRIPTS_DIR it runs tools/corpus/scripts (this repository's own) and, when
# tools/corpus/fetch.py has been run, tools/corpus/fetched (third-party, never committed).
out=${2:-$here/../../zig-out/corpus}
if [ $# -ge 1 ]; then dirs=("$1"); else
  dirs=("$here/scripts")
  [ -d "$here/fetched" ] && dirs+=("$here/fetched")
fi
mkdir -p "$out"
status=0
for vm in true false; do
  (cd "$here/../.." && zig build corpus -Dregister_vm=$vm --prefix "$out/bin-$vm") || exit 1
  : >"$out/result-$vm.txt"
  for d in "${dirs[@]}"; do
    "$out/bin-$vm/bin/corpus" "$d" >>"$out/result-$vm.txt" || status=1
  done
  grep '^corpus (' "$out/result-$vm.txt"
done
if diff <(grep -v '^corpus (' "$out/result-true.txt") <(grep -v '^corpus (' "$out/result-false.txt") >"$out/vm-diff.txt"; then
  echo "backends agree on every script"
else
  echo "backends differ on $(grep -c '^<' "$out/vm-diff.txt") scripts: $out/vm-diff.txt"
  status=1
fi
exit $status
