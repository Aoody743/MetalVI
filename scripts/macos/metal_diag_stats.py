#!/usr/bin/env python3
"""Summarize shader diagnostic counters (SLOT_DIAG) from a game.log.

Usage: metal_diag_stats.py <game.log>

Prints half-wave sync timeouts by pipeline and site, and loop-budget stops by
pipeline, as logged by victory-gpu's backend/metal_diag.rs after each command
buffer ("Metal: half-wave sync timed out", "Metal: a loop budget cut").
"""
import argparse
import collections
import re
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*m")
FIELD = re.compile(r'(\w+)=("([^"]*)"|\S+)')


def fields(line):
    out = {}
    # `ops` is last and holds spaces: everything after it
    if " ops=" in line:
        line, ops = line.split(" ops=", 1)
        out["ops"] = ops.strip()
    for m in FIELD.finditer(line):
        out[m.group(1)] = m.group(3) if m.group(3) is not None else m.group(2)
    return out


def pipelines(ops):
    return sorted(set(re.findall(r"[0-9a-f]{16}", ops or ""))) or [ops or "?"]


def main(path):
    timeouts = collections.Counter()
    sites = collections.defaultdict(collections.Counter)
    buffers = collections.Counter()
    budget = collections.Counter()
    budget_lines = 0
    loops = collections.defaultdict(list)
    parse_errors = 0
    try:
        f = open(path, "rb")
    except OSError as e:
        print(f"error: cannot read {path}: {e.strerror or e}", file=sys.stderr)
        sys.exit(2)
    with f:
        for raw in f:
            line = ANSI.sub("", raw.decode("utf-8", "replace"))
            if "half-wave sync timed out" in line:
                f_ = fields(line)
                try:
                    n = int(f_.get("timeouts", 0))
                    site_entries = []
                    for s in filter(None, f_.get("sites", "").split(",")):
                        site, count = s.split(":")
                        site_entries.append((int(site), int(count)))
                except (TypeError, ValueError):
                    parse_errors += 1
                    continue
                for p in pipelines(f_.get("ops")):
                    timeouts[p] += n
                    buffers[p] += 1
                    for site, count in site_entries:
                        sites[p][site] += count
            elif "a loop budget" in line:
                f_ = fields(line)
                try:
                    waves = int(f_.get("threads", f_.get("waves", 0)))
                except (TypeError, ValueError):
                    parse_errors += 1
                    continue
                budget_lines += 1
                for p in pipelines(f_.get("ops")):
                    budget[p] += waves
                    if f_.get("loops"):
                        loops[p].append(f_["loops"])
    print(f"half-wave sync timeouts: {sum(timeouts.values())} host waves")
    for p, n in timeouts.most_common():
        top = ", ".join(f"{s}:{c}" for s, c in sorted(sites[p].items()))
        print(f"  {p}: {n} in {buffers[p]} command buffers; sites {top}")
    print(f"loop-budget stops: {sum(budget.values())} waves ({budget_lines} lines logged; the log is rate-limited after 64)")
    for p, n in budget.most_common(20):
        print(f"  {p}: {n}")
        for rec in loops[p][:3]:
            print(f"    {rec}")
    if parse_errors:
        print(f"warning: {parse_errors} diagnostic line(s) could not be parsed; "
              f"the counters above exclude those lines", file=sys.stderr)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", help="game.log produced by a Metal run")
    main(ap.parse_args().log)
