#!/bin/bash
# Runs the Metal-backed unit tests of victory-gpu, victory-metal and
# victory-hle under Wine, each test in a process of its own: several tests
# trip the process-wide GPU fuse or share global state on purpose, so one
# process for all makes the later ones fail for the earlier ones' sake.
# Never launches the game.
#
# usage: scripts/macos/gpu-tests.sh [--ignored] [filter]
#   --ignored   also the #[ignore]d tests (most need Metal; some need fixtures)
#   filter      substring of the test names to run
#   WINE_ROOT / GPTK_ROOT as for scripts/run-mac.sh (default: GameHub's)
#   GPU_TESTS_CRATES   crates to test (default: victory-gpu victory-metal victory-hle)
#   GPU_TESTS_TIMEOUT  seconds per test (default 120)
#   F85_DXIL_DIR, F37_DXIL_DIR, F59_DXIL: fixtures; tests without them skip
# Prints PASS / FAIL / SKIP per test and a summary; exit 1 if any failed.
# Logs of failed tests go to $TMPDIR/metalvi-gpu-tests/<test>.log.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
ignored=0
filter=""
for arg in "$@"; do
  case "$arg" in
    --ignored) ignored=1 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) filter="$arg" ;;
  esac
done
crates=(${GPU_TESTS_CRATES:-victory-gpu victory-metal victory-hle})
timeout="${GPU_TESTS_TIMEOUT:-120}"
target=x86_64-pc-windows-gnullvm
export PATH="/opt/homebrew/opt/llvm@21/bin:/opt/homebrew/opt/lld@21/bin:$HOME/.cargo/bin:/opt/homebrew/opt/rustup/bin:$PATH"
command -v cargo >/dev/null || { echo "error: cargo not found (rustup)" >&2; exit 1; }
logs="${TMPDIR:-/tmp}/metalvi-gpu-tests"
rm -rf "$logs"
mkdir -p "$logs"

cd "$REPO_ROOT"
pkgs=()
for c in "${crates[@]}"; do pkgs+=(-p "$c"); done
echo "building test binaries for ${crates[*]}" >&2
exes=$(cargo zigbuild --tests --locked --target "$target" "${pkgs[@]}" --message-format=json 2>"$logs/build.log" |
  python3 -c '
import json, sys
for line in sys.stdin:
    try: m = json.loads(line)
    except ValueError: continue
    if m.get("reason") == "compiler-artifact" and m.get("profile", {}).get("test") \
            and m.get("executable") and "lib" in m["target"]["kind"]:
        print(m["executable"])') || { tail -20 "$logs/build.log" >&2; exit 1; }

run() {
  /usr/bin/perl -e 'alarm shift; exec @ARGV or die "$!\n"' "$timeout" \
    "$SCRIPT_DIR/../run-mac.sh" "$@"
}

pass=0 fail=0 skip=0
failed=()
for exe in $exes; do
  list_args=(--list --format terse)
  if (( ignored )); then list_args+=(--include-ignored); fi
  names=$(run "$exe" "${list_args[@]}" 2>/dev/null | sed -n 's/: test$//p' | grep -F -- "$filter" || true)
  for t in $names; do
    log="$logs/${t//::/__}.log"
    # Through a pipe: under Wine, `>` into a file drops the console output.
    { rc=0; run "$exe" --exact "$t" --include-ignored --nocapture 2>&1 || rc=$?; echo "gpu-tests: exit $rc"; } | cat >"$log"
    rc=$(sed -n 's/^gpu-tests: exit //p' "$log" | tail -1)
    if (( rc == 0 )) && grep -q '^skipped:' "$log"; then
      skip=$((skip + 1))
      printf 'SKIP %s  (%s)\n' "$t" "$(grep -m1 '^skipped:' "$log" | sed 's/^skipped: //')"
      rm -f "$log"
    elif (( rc == 0 )) && grep -q '^test result: ok. 1 passed' "$log"; then
      pass=$((pass + 1))
      printf 'PASS %s\n' "$t"
      rm -f "$log"
    else
      fail=$((fail + 1))
      failed+=("$t")
      why=$(grep -m1 -A1 'panicked at' "$log" | tail -1 | cut -c1-120 || true)
      (( rc == 142 )) && why="timeout after ${timeout}s"
      printf 'FAIL %s  (%s)\n' "$t" "${why:-exit $rc}"
    fi
  done
done

printf '\n%d passed, %d failed, %d skipped\n' "$pass" "$fail" "$skip"
if (( fail )); then
  printf 'logs: %s\n' "$logs"
  exit 1
fi
