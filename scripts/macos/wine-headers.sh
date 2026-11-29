#!/bin/bash
# Development headers for native/victorymetal/build.sh, for a Wine that ships
# without them (GameHub's Wine-Proton has an empty include/). Takes the
# include/ tree of the official Wine source release whose version the
# target Wine reports, and lays it out the way an installed Wine does:
#   <out>/include/wine/*.h          (wine/unixlib.h, wine/debug.h, ...)
#   <out>/include/wine/windows/*.h  (winternl.h, windef.h, ...)
# Prints <out>; pass it to build.sh as WINE_HEADERS.
#
# usage: wine-headers.sh [--print-dir]
#   WINE_ROOT=<wine install>        the Wine whose version to match
#                                   (default: GameHub's first installation)
#   WINE_HEADERS_VERSION=<x.y>      use this release instead of asking Wine
#   METALVI_STATE_DIR=<dir>         where to keep them (default as run-mac.sh)
#   --print-dir                     only print where they would go
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

if [[ -z "${WINE_HEADERS_VERSION:-}" ]]; then
  if [[ -z "${WINE_ROOT:-}" ]]; then
    GAMEHUB_ENGINE_DIR="${GAMEHUB_ENGINE_DIR:-$HOME/Library/Application Support/com.gamemac.www/wine-engine}"
    WINE_ROOT="$(ls -d "$GAMEHUB_ENGINE_DIR"/containers/wine_installations/* 2>/dev/null | head -n 1 || true)"
  fi
  if [[ -z "${WINE_ROOT:-}" || ! -x "$WINE_ROOT/bin/wine" ]]; then
    echo "error: no Wine found. Set WINE_ROOT, or WINE_HEADERS_VERSION=<x.y>." >&2
    exit 1
  fi
  # "wine-11.0-g1c307d7765b" (Proton/GameHub), "wine-11.0", "wine-10.19 (Staging)"
  reported="$("$WINE_ROOT/bin/wine" --version 2>/dev/null || true)"
  WINE_HEADERS_VERSION="$(printf '%s' "$reported" | sed -nE 's/^wine-([0-9]+\.[0-9]+(\.[0-9]+)?).*/\1/p')"
  if [[ -z "$WINE_HEADERS_VERSION" ]]; then
    echo "error: cannot read a version from '$reported'. Set WINE_HEADERS_VERSION=<x.y>." >&2
    exit 1
  fi
fi
version="$WINE_HEADERS_VERSION"
major="${version%%.*}"
rest="${version#*.}"
minor="${rest%%.*}"
# WineHQ keeps stable releases (x.0, x.0.y) under x.0/ and development
# releases (x.1 ... x.21) under x.x/.
if [[ "$minor" == "0" ]]; then series="$major.0"; else series="$major.x"; fi

STATE_ROOT="${METALVI_STATE_DIR:-${XDG_STATE_HOME:-$HOME/.local/state}/metalvi}"
out="$STATE_ROOT/wine-headers-$version"
case "$out/" in
  "$REPO_ROOT"/*)
    echo "error: $out must be outside the MetalVI repository." >&2
    exit 1
    ;;
esac

if [[ "${1:-}" == "--print-dir" ]]; then
  printf '%s\n' "$out"
  exit 0
fi

if [[ -f "$out/include/wine/unixlib.h" && -f "$out/include/wine/windows/winternl.h" ]]; then
  printf '%s\n' "$out"
  exit 0
fi

url="https://dl.winehq.org/wine/source/$series/wine-$version.tar.xz"
work="$(mktemp -d "${TMPDIR:-/tmp}/metalvi-wine-headers.XXXXXX")"
trap 'rm -rf "$work"' EXIT
echo "fetching $url" >&2
curl -fsSL --retry 2 -o "$work/wine.tar.xz" "$url"
echo "sha256 $(shasum -a 256 "$work/wine.tar.xz" | cut -d' ' -f1)" >&2
# Only the headers; nothing in the archive is run.
tar -xJf "$work/wine.tar.xz" -C "$work" "wine-$version/include"
src="$work/wine-$version/include"
[[ -f "$src/wine/unixlib.h" ]] || { echo "error: wine-$version has no include/wine/unixlib.h" >&2; exit 1; }

staged="$work/out"
mkdir -p "$staged/include/wine/windows"
cp -R "$src/wine/." "$staged/include/wine/"
for entry in "$src"/*; do
  [[ "$(basename "$entry")" == "wine" ]] && continue
  cp -R "$entry" "$staged/include/wine/windows/"
done
mkdir -p "$(dirname "$out")"
rm -rf "$out"
mv "$staged" "$out"
printf '%s\n' "$out"
