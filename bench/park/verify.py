import sys, numpy as np
lines = open(sys.argv[1]).read().split("\n")
mib = int(sys.argv[2]); n = mib*1024*1024//4
assert lines[-2] == "DONE", "job did not finish"
rows = [l.split() for l in lines[:-2]]
x = np.zeros(4096); idx = np.arange(0, n, max(1, n//7)); big = (idx % 1000).astype(np.float64)
gaps = []
prev_t = None
for i, (s, t, cs, bs) in enumerate(rows):
    assert int(s) == i, f"step {s} at line {i}"
    x = np.remainder(x*1.000001 + i, 1e9)
    big = (big + 1.0) % 1000.0
    assert abs(x.sum() - float(cs)) <= 1e-6*max(1,abs(x.sum())), f"checksum diverges at step {i}"
    assert abs(big.sum() - float(bs)) < 1.0, f"ballast diverges at step {i}: {big.sum()} vs {bs}"
    t = float(t)
    if prev_t is not None: gaps.append((t-prev_t, i))
    prev_t = t
gaps.sort(reverse=True)
print(f"OK {len(rows)} steps contiguous, checksums match; biggest gaps: " + ", ".join(f"{g:.2f}s@{i}" for g,i in gaps[:3]))
