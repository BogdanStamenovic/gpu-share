import sys, time, torch
sys.path.insert(0, sys.argv[1])
import gpu_share
gpu_share.URL = sys.argv[2] if len(sys.argv) > 2 else gpu_share.URL
t0 = time.time()
with gpu_share.gpu_lease("live-interactive", mib=int(sys.argv[3]) if len(sys.argv) > 3 else 7000, cls="interactive", wait_s=60) as l:
    print(f"granted in {time.time()-t0:.2f}s managed={l.managed} id={l.id}", flush=True)
    x = torch.empty((int(sys.argv[3]) - 1000 if len(sys.argv) > 3 else 6000) * 1024 * 1024 // 4, device="cuda"); x.fill_(1); torch.cuda.synchronize()
    time.sleep(12)
    del x
print("interactive done", flush=True)
