#!/bin/bash
# Regenerates src/sys.rs from native/victorymetal/src/winemetal.h (x86_64 Windows ABI).
# usage: gen-sys.sh [--target <clang triple>] [--out <file>]
#   --target x86_64-apple-darwin --out /tmp/sys-darwin.rs: the same bindings
#   for the native macOS host (L3 N4), to diff against src/sys.rs: they must
#   match (winemetal.h uses fixed-width types only).
set -eu
cd "$(dirname "$0")"
TARGET=x86_64-pc-windows-gnu
OUTPUT=src/sys.rs
while [ $# -gt 0 ]; do
  case "$1" in
    --target) TARGET="$2"; shift 2 ;;
    --out) OUTPUT="$2"; shift 2 ;;
    *) echo "usage: gen-sys.sh [--target <triple>] [--out <file>]" >&2; exit 2 ;;
  esac
done
export PATH="/opt/homebrew/opt/llvm@21/bin:$HOME/.cargo/bin:$PATH" LIBCLANG_PATH=/opt/homebrew/opt/llvm@21/lib
TMP="$(mktemp -t sys.rs.XXXXXX)"
trap 'rm -f "$TMP"' EXIT
bindgen ../../native/victorymetal/src/winemetal.h --allowlist-file '.*winemetal\.h' \
  --no-layout-tests --use-core --default-enum-style newtype --no-doc-comments \
  -o "$TMP" -- --target="$TARGET" -x c -std=c11
python3 -I gen-dyn.py "$TMP" "$OUTPUT"
