# Deterministic CUDA job: holds N MiB of tensors, one step every 0.2 s.
# Each line: step, wall time, checksum. After the run, verify.py recomputes the
# checksum chain on the CPU: a GPU state corrupted by park/resume breaks it.
import sys, time, torch
mib = int(sys.argv[1]); steps = int(sys.argv[2]); out = open(sys.argv[3], "w", buffering=1)
dev = "cuda"
n = mib * 1024 * 1024 // 4
big = torch.empty(n, device=dev, dtype=torch.float32)  # VRAM ballast, also checked
C = 1 << 24
for i in range(0, n, C):
    big[i:i+C] = torch.arange(i, min(n, i+C), device=dev, dtype=torch.int64).remainder_(1000).to(torch.float32)
torch.cuda.empty_cache()
x = torch.zeros(4096, device=dev, dtype=torch.float64)
for s in range(steps):
    x = (x * 1.000001 + s) .remainder(1e9)
    big.add_(1.0).remainder_(1000.0)
    torch.cuda.synchronize()
    out.write(f"{s} {time.time():.3f} {x.sum().item():.6f} {big[::max(1,n//7)].sum().item():.1f}\n")
    time.sleep(0.2)
out.write("DONE\n")
