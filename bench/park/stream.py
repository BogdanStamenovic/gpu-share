import json, sys, time, urllib.request
req = urllib.request.Request("http://127.0.0.1:11499/v1/chat/completions", method="POST",
    headers={"content-type": "application/json"},
    data=json.dumps({"model": "t-qwen4b", "stream": True, "temperature": 0, "seed": 1, "max_tokens": 700,
        "messages": [{"role": "user", "content": "Count from 1 to 400 in words, comma separated."}]}).encode())
t0 = time.time(); last = t0; gaps = []; text = []; n = 0
with urllib.request.urlopen(req, timeout=600) as r:
    for line in r:
        line = line.strip()
        if not line.startswith(b"data:") or line == b"data: [DONE]": continue
        d = json.loads(line[5:])
        c = d["choices"][0]["delta"].get("content") or ""
        if c:
            now = time.time(); gaps.append((now - last, n)); last = now; n += 1; text.append(c)
            if n % 50 == 0: print(f"{now - t0:6.1f}s token {n}", flush=True)
gaps.sort(reverse=True)
open(sys.argv[1], "w").write("".join(text))
print(f"done: {n} tokens in {time.time() - t0:.1f}s; biggest gaps: " + ", ".join(f"{g:.2f}s@{i}" for g, i in gaps[:3]), flush=True)
