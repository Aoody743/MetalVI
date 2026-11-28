#!/usr/bin/env python3
"""T3 F5: compare a replayed frame package with its recording.

framepkg_compare.py <package dir> [<run dir> <frame>]

- Exact: every reference texture (reference/textures.*) against the replay's
  (replay/textures.*, written by the `replay_package` test): differing bytes.
- With a run: each `frames/frameNNNNNN-rtK.png` capture is matched to its
  texture by the resource the game log names for it ("capturing a texture
  name=... resource=..."); the reference and the replay are converted to
  8-bit RGB like the captures (level 0, slice 0; the formats below only),
  scaled to the capture's size and compared (mean absolute difference per
  channel, 0..255). PNGs of both go to <package>/compare/.
"""
import re
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

LAYOUT = {70: (4, "rgba8"), 71: (4, "rgba8"), 80: (4, "bgra8"), 81: (4, "bgra8"), 30: (2, "rg8"), 10: (1, "r8"),
          115: (8, "rgba16f"), 125: (16, "rgba32f"), 25: (2, "r16f"), 55: (4, "r32f"), 252: (4, "r32f"), 90: (4, "rgb10a2")}


def defs(pkg):
    b = (pkg / "textures.defs").read_bytes()
    assert b[:8] == b"VPKTEX01", "textures.defs"
    at, out = 8, {}
    while at < len(b):
        tid, key = struct.unpack_from("<IQ", b, at)
        at += 12
        (n,) = struct.unpack_from("<I", b, at)
        at += 4 + n
        v = struct.unpack_from("<9I", b, at)
        at += 36 + 1
        out[tid] = dict(id=tid, key=key, pixel=v[0], width=v[1], height=v[2], mips=v[4], slices=v[5])
    return out


def blobs(idx, binf):
    if not idx.exists():
        return {}
    b, out = idx.read_bytes(), {}
    with open(binf, "rb") as f:
        for at in range(0, len(b), 24):
            tid, _, off, n = struct.unpack_from("<IIQQ", b, at)
            f.seek(off)
            out[tid] = f.read(n)
    return out


def rgb8(d, data):
    bpp, kind = LAYOUT.get(d["pixel"], (0, None))
    if kind is None:
        return None
    w, h = d["width"], d["height"]
    a = np.frombuffer(data[: w * h * bpp], dtype=np.uint8)
    if kind in ("rgba8", "bgra8"):
        px = a.reshape(h, w, 4)[:, :, :3]
        return px[:, :, ::-1] if kind == "bgra8" else px
    if kind == "rg8":
        px = a.reshape(h, w, 2)
        return np.dstack([px, np.zeros((h, w), np.uint8)])
    if kind == "r8":
        g = a.reshape(h, w)
        return np.dstack([g, g, g])
    if kind == "rgb10a2":
        v = a.view("<u4").reshape(h, w)
        return np.dstack([((v >> s) & 1023) >> 2 for s in (0, 10, 20)]).astype(np.uint8)
    f = {"rgba16f": "<f2", "rgba32f": "<f4", "r16f": "<f2", "r32f": "<f4"}[kind]
    v = a.view(f).astype(np.float32)
    ch = {"rgba16f": 4, "rgba32f": 4, "r16f": 1, "r32f": 1}[kind]
    v = v.reshape(h, w, ch)
    v = v[:, :, :3] if ch == 4 else np.repeat(v, 3, axis=2)
    return (np.clip(np.nan_to_num(v), 0, 1) * 255 + 0.5).astype(np.uint8)


def main():
    pkg = Path(sys.argv[1])
    d = defs(pkg)
    ref = blobs(pkg / "reference/textures.idx", pkg / "reference/textures.bin")
    rep = blobs(pkg / "replay/textures.idx", pkg / "replay/textures.bin")
    print(f"reference textures {len(ref)}, replayed {len(rep)}")
    same = 0
    for tid, want in sorted(ref.items()):
        got = rep.get(tid)
        if got is None:
            print(f"  texture {tid}: not replayed")
            continue
        n = min(len(want), len(got))
        diff = int(np.count_nonzero(np.frombuffer(want[:n], np.uint8) != np.frombuffer(got[:n], np.uint8))) + abs(len(want) - len(got))
        same += diff == 0
        if diff:
            t = d.get(tid, {})
            print(f"  texture {tid} resource {t.get('key')} format {t.get('pixel')} {t.get('width')}x{t.get('height')}: {diff} of {len(want)} bytes differ")
    print(f"identical: {same}/{len(ref)}")
    if len(sys.argv) < 4:
        return
    run, frame = Path(sys.argv[2]), int(sys.argv[3])
    log = (run / "game.log").read_bytes().decode("utf-8", "replace")
    log = re.sub(r"\x1b\[[0-9;]*m", "", log)
    by_key = {t["key"]: t for t in d.values()}
    out = pkg / "compare"
    out.mkdir(exist_ok=True)
    name = f"frame{frame:06d}"
    for m in re.finditer(rf'capturing a texture name="({name}(?:-rt\d+)?)" resource=(\d+)', log):
        cap_name, key = m.group(1), int(m.group(2))
        cap = run / "frames" / f"{cap_name}.png"
        t = by_key.get(key)
        if t is None:
            print(f"  {cap_name}: resource {key} not in the package")
            continue
        line = f"  {cap_name}: texture {t['id']} format {t['pixel']} {t['width']}x{t['height']}"
        imgs = {}
        for label, src in (("reference", ref), ("replay", rep)):
            px = rgb8(t, src[t["id"]]) if t["id"] in src else None
            if px is not None:
                imgs[label] = Image.fromarray(px)
                imgs[label].save(out / f"{cap_name}-{label}.png")
        if not imgs:
            print(line + ": not converted (format or no contents)")
            continue
        if cap.exists():
            c = Image.open(cap).convert("RGB")
            for label, im in imgs.items():
                s = np.asarray(im.resize(c.size, Image.BOX), np.int16)
                line += f"; {label} vs capture mean |d| {np.abs(s - np.asarray(c, np.int16)).mean():.2f}"
        if len(imgs) == 2:
            line += f"; replay vs reference max |d| {np.abs(np.asarray(imgs['replay'], np.int16) - np.asarray(imgs['reference'], np.int16)).max()}"
        print(line)


if __name__ == "__main__":
    main()
