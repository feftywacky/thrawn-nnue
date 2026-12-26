"""Builds a binpack from ranges spread evenly over a remote one.

    subset.py URL OUT GIGABYTES [--ranges N] [--phase P] [--threads T]

Each range is cut at the file's own chunk boundaries, and the chunks of all
ranges are written in turn, so neighbours in OUT come from all over the source.
`--phase` in [0, 1) shifts the ranges within their stride: ranges of different
phases do not overlap as long as they leave room for each other.
"""
import argparse, concurrent.futures as cf, struct, sys, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("url"); ap.add_argument("out"); ap.add_argument("gb", type=float)
ap.add_argument("--ranges", type=int, default=96)
ap.add_argument("--phase", type=float, default=0.0)
ap.add_argument("--threads", type=int, default=16)
a = ap.parse_args()

def get(lo, hi):
    for attempt in range(8):
        try:
            r = urllib.request.Request(a.url, headers={"Range": f"bytes={lo}-{hi - 1}", "User-Agent": "curl/8"})
            with urllib.request.urlopen(r, timeout=60) as f:
                data = f.read()
                size = int(f.headers["Content-Range"].split("/")[1])
            if len(data) == min(hi, size) - lo:
                return data, size
        except Exception as e:
            print(f"range {lo}: {e}", file=sys.stderr)
        time.sleep(2 + 3 * attempt)
    raise SystemExit(f"range {lo}-{hi} failed")

def chunks(data):
    """The whole chunks inside `data`: a header counts once the next one follows it."""
    at = data.find(b"BINP")
    while at >= 0:
        ends, p = [at], at
        while p + 8 <= len(data) and data[p:p + 4] == b"BINP":
            p += 8 + struct.unpack_from("<I", data, p + 4)[0]
            if p <= len(data):
                ends.append(p)
        if len(ends) >= 3:
            return [data[x:y] for x, y in zip(ends, ends[1:])]
        at = data.find(b"BINP", at + 1)
    raise SystemExit("no chunks in a range")

t0 = time.time()
_, size = get(0, 16)
stride = size / a.ranges
length = int(a.gb * 1e9 / a.ranges) + 2_500_000
assert length < stride * (1 - a.phase) or a.phase == 0, "ranges reach past their stride"
starts = [int((i + a.phase) * stride) for i in range(a.ranges)]
with cf.ThreadPoolExecutor(a.threads) as pool:
    parts = list(pool.map(lambda lo: chunks(get(lo, min(lo + length, size))[0]), starts))
written = 0
with open(a.out, "wb") as f:
    for turn in range(max(map(len, parts))):
        for part in parts:
            if turn < len(part):
                f.write(part[turn]); written += len(part[turn])
print(f"{written} bytes in {sum(map(len, parts))} chunks from {a.ranges} ranges, {time.time() - t0:.0f} s")
