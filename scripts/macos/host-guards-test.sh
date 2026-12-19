#!/usr/bin/env bash
# Checks that need a Mac and Metal, and neither Wine nor game files:
#   - launch and warm-up keep the machine awake with caffeinate
#   - present conversion turns NaN and infinity into black
#   - RG32Uint textures are created without ShaderAtomic
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
fail=0

need() {
  if ! grep -Fq "$2" "$1"; then
    echo "FAIL $1 does not contain: $2" >&2
    fail=1
  else
    echo "PASS $1 contains: $2"
  fi
}

bash -n "$ROOT/scripts/run-mac.sh"
bash -n "$ROOT/scripts/macos/warm-metal.sh"
need "$ROOT/scripts/run-mac.sh" 'caffeinate -dim'
need "$ROOT/scripts/macos/warm-metal.sh" 'caffeinate -dim'
need "$ROOT/native/victorymetal/src/unix/winemetal_unix.c" 'beginActivityWithOptions:NSActivityUserInitiatedAllowingIdleSystemSleep'
need "$ROOT/crates/victory-metal/src/present/convert.metal" 'finite_or_zero'
need "$ROOT/crates/victory-gpu/src/backend/metal_texture.rs" 'ShaderAtomic stays off'

OUT="$(mktemp -d "${TMPDIR:-/tmp}/metalvi-host-guards.XXXXXX")"
trap 'rm -rf "$OUT"' EXIT

clang -fobjc-arc -framework Metal -framework Foundation \
  -o "$OUT/present_finite" "$ROOT/native/victorymetal/test/present_finite.m"
"$OUT/present_finite" "$ROOT/crates/victory-metal/src/present/convert.metal"

clang -fobjc-arc -framework Metal -framework Foundation \
  -o "$OUT/texture_atomic_usage" "$ROOT/native/victorymetal/test/texture_atomic_usage.m"
"$OUT/texture_atomic_usage"

# The activity token used by the Wine unix library can be created in-process.
cat > "$OUT/activity.m" << 'EOF'
#import <Foundation/Foundation.h>
int main(void) {
  id token = [[NSProcessInfo processInfo]
      beginActivityWithOptions:NSActivityUserInitiatedAllowingIdleSystemSleep
                        reason:@"MetalVI host guard test"];
  if (!token) return 1;
  [[NSProcessInfo processInfo] endActivity:token];
  return 0;
}
EOF
clang -fobjc-arc -framework Foundation -o "$OUT/activity" "$OUT/activity.m"
"$OUT/activity"
echo "PASS App Nap activity token"

# caffeinate runs a command and returns its status.
/usr/bin/caffeinate -dim /usr/bin/true
echo "PASS caffeinate runs a command"

if [[ "$fail" -ne 0 ]]; then
  exit 1
fi
echo "host guards: ok"
