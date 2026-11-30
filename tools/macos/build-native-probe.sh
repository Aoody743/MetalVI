#!/bin/sh
# Builds the native host's stand-in title (tests/fixtures/native-probe): a
# freestanding x86-64 PE (no CRT) and the DLL it imports.
# Usage: tools/macos/build-native-probe.sh [output.exe]
# The default output is target/fixtures/native-probe.exe; victory-probe-dll.dll
# is written beside it. Prints the path.
#
# From LakshanSivakumar/Native-Victory-macOS 2681728
# `tools/macos/build-native-probe.sh`, GPL-3.0. Changed for MetalVI: Homebrew
# llvm@21 / lld@21 (the versions our other cross builds use) drive the build
# directly, and kernel32.dll's import library comes from
# kernel32-probe.def, so no MinGW sysroot is needed.
set -e
cd "$(dirname "$0")/../.."
SRC=tests/fixtures/native-probe
OUT="${1:-target/fixtures/native-probe.exe}"
LLVM="${LLVM_PREFIX:-/opt/homebrew/opt/llvm@21}"
LLD="${LLD_PREFIX:-/opt/homebrew/opt/lld@21}"
# Name the cross tool that is missing rather than fail on it half way.
for tool in "$LLVM/bin/llvm-dlltool" "$LLVM/bin/clang" "$LLD/bin/ld.lld"; do
    if [ ! -e "$tool" ]; then
        echo "build-native-probe.sh: $tool is missing. Install the cross tools with" \
            "'brew install llvm@21 lld@21', or set LLVM_PREFIX or LLD_PREFIX." >&2
        exit 1
    fi
done
mkdir -p "$(dirname "$OUT")"
WORK="$(dirname "$OUT")/native-probe-libs"
mkdir -p "$WORK"
for def in xgameruntime victory-probe-host victory-probe-dll ucrtbase-probe ucrt-math kernel32-probe; do
    "$LLVM/bin/llvm-dlltool" -m i386:x86-64 -d "$SRC/$def.def" -l "$WORK/lib$def.a"
done
# Import libraries for the network, media and audio DLLs (probe_net.c).
for def in probe-ws2 probe-winhttp probe-mfplat probe-xaudio2 probe-d3d12; do
    "$LLVM/bin/llvm-dlltool" -m i386:x86-64 -d "$SRC/$def.def" -l "$WORK/lib$def.a"
done
CC="$LLVM/bin/clang --target=x86_64-w64-windows-gnu -fuse-ld=$LLD/bin/ld.lld -Qunused-arguments"
FLAGS="-O1 -ffreestanding -fno-builtin -fno-stack-protector -mno-stack-arg-probe \
    -fms-extensions -fasynchronous-unwind-tables -fexceptions -Xclang -fasync-exceptions \
    -fno-emulated-tls -nostdlib"
# The DLL the probe imports, built first: it goes beside the probe, as a
# title's DLLs do. Its own preferred base is not the probe's.
$CC -shared $FLAGS \
    -Wl,--entry,DllMain -Wl,--subsystem,console -Wl,--dynamicbase \
    -Wl,--image-base,0x150000000 \
    -L"$WORK" "$SRC/probe_dll.c" "$SRC/victory-probe-dll.def" -lkernel32-probe \
    -o "$(dirname "$OUT")/victory-probe-dll.dll"
# No CRT: the probe's entry point is probe_main, which the host calls itself.
# --dynamicbase gives it base relocations; the preferred base is above 4 GiB
# like a console title's.
$CC $FLAGS \
    -Wl,--entry,probe_main -Wl,--subsystem,console -Wl,--dynamicbase \
    -Wl,--image-base,0x140000000 -Wl,--export-all-symbols \
    -L"$WORK" "$SRC/probe.c" "$SRC/probe_net.c" "$SRC/probe_rosetta.c" -lxgameruntime -lvictory-probe-host -lvictory-probe-dll -lucrtbase-probe -lucrt-math \
    -lprobe-ws2 -lprobe-winhttp -lprobe-mfplat -lprobe-xaudio2 -lprobe-d3d12 -lkernel32-probe -o "$OUT"
echo "$OUT"
