# -*- coding: utf-8 -*-
"""GPU backward 压力探测：定位 WSL VM 崩溃是否由反向传播 GPU 负载触发。"""
import time
import torch

print("torch", torch.__version__, "cuda avail", torch.cuda.is_available(), flush=True)
dev = "cuda"
torch.manual_seed(0)
w = [torch.randn(768, 768, device=dev, requires_grad=True) for _ in range(12)]
b = [torch.randn(768, device=dev, requires_grad=True) for _ in range(12)]

t0 = time.time()
for it in range(600):
    x = torch.randn(4, 450, 768, device=dev)
    for l in range(12):
        x = torch.nn.functional.gelu(x @ w[l] + b[l])
    loss = x.sum()
    loss.backward()
    for p in w + b:
        p.grad = None
    if it % 10 == 0:
        print(f"iter {it} ok ({time.time()-t0:.0f}s)", flush=True)
print("ALL 600 ITERS DONE", flush=True)
