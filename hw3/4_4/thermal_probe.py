# -*- coding: utf-8 -*-
"""持续 GPU 负载 + 温度记录：验证训练崩溃是否由热/持续负载触发。"""
import os
import subprocess
import time

import torch

dev = "cuda"
torch.manual_seed(0)
w = [torch.randn(768, 768, device=dev, requires_grad=True) for _ in range(12)]
b = [torch.randn(768, device=dev, requires_grad=True) for _ in range(12)]
opt = torch.optim.AdamW(w + b, lr=1e-4)

out = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "results", "thermal_probe.log"), "a", encoding="utf-8")


def temp():
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,power.draw",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip()
    except Exception:
        return "temp-read-fail"


out.write(f"start {time.strftime('%H:%M:%S')} idle_temp={temp()}\n")
out.flush()
t0 = time.time()
for it in range(20000):
    x = torch.randn(4, 450, 768, device=dev)
    for l in range(12):
        x = torch.nn.functional.gelu(x @ w[l] + b[l])
    loss = x.sum()
    loss.backward()
    opt.step()
    opt.zero_grad()
    if it % 60 == 0:
        out.write(f"iter {it} t={time.time()-t0:.0f}s temp={temp()}\n")
        out.flush()
out.write(f"DONE 20000 iters in {time.time()-t0:.0f}s\n")
out.flush()
