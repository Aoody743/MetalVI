#!/bin/bash
# victorymetal for the native macOS host (L3 N4): one dylib, no Wine.
#
# The PE-side thunks (winemetal_thunks.c, msc_thunks.c) and
# the unix side (src/unix) are built together with -DNATIVE: a "unix call" is
# then a call through the unix side's function table (wineunixlib.h), the
# Win32 event the unix side signals is the host's callback (WMTSetEventHook),
# and the view-from-HWND call takes the host's CAMetalLayer
# (CreateMetalViewFromLayer). victory-metal loads it with dlopen
# (crates/victory-metal/src/sys.rs).
#
# usage: build-native.sh [x86_64|arm64 ...]   (default: both)
# Output: build-native/<arch>/libvictorymetal.dylib and libvictorymsc.dylib
# (Apple's Metal Shader Converter under its own name, as build.sh does: it is
# Apple's and stays out of the repository, like build/).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
SRC="$HERE/src"
OUT_ROOT="${OUT:-$HERE/build-native}"
ARCHS=("$@")
[ ${#ARCHS[@]} -gt 0 ] || ARCHS=(x86_64 arm64)
MSC_SRC=/usr/local/lib/libmetalirconverter.dylib
[ -f "$MSC_SRC" ] || { echo "no Metal Shader Converter at $MSC_SRC" >&2; exit 1; }

for ARCH in "${ARCHS[@]}"; do
  OUT="$OUT_ROOT/$ARCH"
  mkdir -p "$OUT/obj"
  MSC_LIB="$OUT/libvictorymsc.dylib"
  if [ ! -f "$MSC_LIB" ] || [ "$MSC_SRC" -nt "$MSC_LIB" ]; then
    lipo "$MSC_SRC" -thin "$ARCH" -output "$MSC_LIB" 2>/dev/null || cp "$MSC_SRC" "$MSC_LIB"
    chmod u+w "$MSC_LIB"
    install_name_tool -id @rpath/libvictorymsc.dylib "$MSC_LIB"
    codesign -f -s - "$MSC_LIB"
  fi
  CFLAGS=(-arch "$ARCH" -O2 -DNDEBUG -DNATIVE -fblocks -I"$SRC" -I"$SRC/airconv" -I/usr/local/include)
  OBJS=()
  # The former PE side: plain C. Not airconv_thunks.c: its SM50* exports
  # would call the unix stubs of the same names (airconv_stubs.c), which
  # natively are those exports themselves.
  for f in winemetal_thunks.c msc_thunks.c; do
    o="$OUT/obj/pe_${f%.c}.o"
    clang "${CFLAGS[@]}" -c -o "$o" "$SRC/$f"
    OBJS+=("$o")
  done
  # The unix side, as build.sh compiles it (Objective-C).
  for f in winemetal_unix.c cache.c airconv_stubs.c msc_unix.c vm_unix.m; do
    o="$OUT/obj/unix_${f%.*}.o"
    clang "${CFLAGS[@]}" -ObjC -c -o "$o" "$SRC/unix/$f"
    OBJS+=("$o")
  done
  clang -arch "$ARCH" -dynamiclib -o "$OUT/libvictorymetal.dylib" "${OBJS[@]}" "$MSC_LIB" \
    -Wl,-install_name,@rpath/libvictorymetal.dylib -Wl,-rpath,@loader_path \
    -weak_framework CoreFoundation -weak_framework Metal -framework MetalFX -weak_framework Foundation \
    -weak_framework CoreGraphics -weak_framework QuartzCore -weak_framework ColorSync -weak_framework Cocoa -lsqlite3
  rm -rf "$OUT/obj"
  ls -l "$OUT/libvictorymetal.dylib"
done
