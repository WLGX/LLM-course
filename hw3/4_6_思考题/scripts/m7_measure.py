# -*- coding: utf-8 -*-
"""
4.6 M7 资源账本——"估算 vs 实测"层（真实运行）

背景（L2 part2 第 225–226 张）：
  给定模拟配置：N=7e9 参数（含嵌入）、D=140e9 token、V=32000、d=4096、
  标准 GQA 缓存：L=32 层、B=1 请求、s=8192 已缓存位置、h_KV=8 头、d_h=128 维、
  BF16=2 字节。讲义答案：FLOPs=5.88e21；权重 14GB；KV 1GiB；主项 15.074GB；
  B=2 时 16.147GB 超 16GB 上限。讲义注记明确指出："主项低于16GB仍不能保证运行，
  临时空间与运行库可能越界，这正是估算和实测的区别"。

本脚本在 RTX 3050 Laptop 4GB 上把账本的每一条"估算"落到实测：
  1) KV 公式逐字节验证：按 [L, B, s, h_KV, d_h] 真实分配 K/V 张量（bf16），
     用 torch.cuda.memory_allocated 差分测量，与公式 2·L·B·s·h_KV·d_h·2 字节对照；
  2) 权重字节规则验证：对真实训练产物 models/punct_best/model.safetensors，
     核对"文件字节 == 参数量 × 每参数字节"（估算账本同一条规则）；
  3) CUDA 上下文/运行库常数开销：空载时 torch.cuda.memory_reserved 的实际占用；
  4) 分配器取整：请求非对齐字节数时 memory_allocated 的取整行为。
  5) 结论对照：把"15.074GB 主项 + 实测常数开销"与 16GB 上限并排，
     量化讲义"正余量可能被动态状态消耗"的判断。

用法：python m7_measure.py --out results/m7_measure.json
注意：内存测量必须独占 GPU 运行（勿与其他训练并发）。
"""
import argparse
import json
import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def mb(x):
    return round(x / 2**20, 3)


def measure_kv(L, B, s, h_kv, d_h, device):
    """分配 [L, B, s, h_kv, d_h] 的 K 与 V（bf16），测量 allocator 增量。"""
    assert torch.cuda.is_available()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    tensors = []
    for _ in range(L):
        tensors.append(torch.empty(B, s, h_kv, d_h, dtype=torch.bfloat16, device=device))
        tensors.append(torch.empty(B, s, h_kv, d_h, dtype=torch.bfloat16, device=device))
    torch.cuda.synchronize()
    used = torch.cuda.memory_allocated() - base
    theory = 2 * L * B * s * h_kv * d_h * 2  # 2(K/V)·L·B·s·h_KV·d_h·2字节
    per_tensor = B * s * h_kv * d_h * 2
    out = {
        "L": L, "B": B, "s": s, "h_kv": h_kv, "d_h": d_h,
        "n_tensors": len(tensors),
        "theory_bytes": theory,
        "measured_allocated_bytes": used,
        "diff_bytes": used - theory,
        "per_tensor_bytes": per_tensor,
        "measured_MiB": mb(used),
        "theory_MiB": mb(theory),
    }
    del tensors
    torch.cuda.empty_cache()
    return out


def measure_context_overhead(device):
    """空载时驱动视角占用（torch 分配器账上为 0 的部分 = 上下文+运行库+共享桌面）。"""
    torch.cuda.empty_cache()
    alloc = torch.cuda.memory_allocated()
    resv = torch.cuda.memory_reserved()
    free, total = torch.cuda.mem_get_info(device)
    return {
        "device": torch.cuda.get_device_name(device),
        "total_MiB": round(total / 2**20, 1),
        "allocated_at_idle_bytes": alloc,
        "reserved_at_idle_bytes": resv,
        "reserved_minus_allocated_MiB": mb(resv - alloc),
        "driver_free_MiB": mb(free),
        "driver_used_MiB": mb(total - free),
        "note": "driver_used 是驱动视角的全部占用（CUDA 上下文 + 运行库 + 本机为笔记本共享"
                "显存、含桌面合成器），torch 分配器账上为 0 —— 讲义'临时空间与运行库'"
                "在本机的实测值；注意空载时 torch 的 memory_reserved/allocated 均为 0，"
                "但驱动已占用 driver_used MiB",
    }


def measure_rounding(device):
    """非对齐请求的分配取整。"""
    torch.cuda.empty_cache()
    results = []
    for n in (1, 511, 512, 513, 4096, 8192, 1000003):
        base = torch.cuda.memory_allocated()
        t = torch.empty(n, dtype=torch.uint8, device=device)
        torch.cuda.synchronize()
        delta = torch.cuda.memory_allocated() - base
        results.append({"requested_bytes": n, "allocated_delta_bytes": delta,
                        "overhead_bytes": delta - n})
        del t
    torch.cuda.empty_cache()
    return results


def measure_safetensors(model_dir):
    """权重字节 == 参数量×每参数字节，用真实模型文件验证。"""
    from safetensors.torch import load_file
    st = os.path.join(model_dir, "model.safetensors")
    disk_bytes = os.path.getsize(st)
    tensors = load_file(st, device="cpu")
    total = 0
    n_tensors = 0
    by_dtype = {}
    for name, t in tensors.items():
        nbytes = t.numel() * t.element_size()
        total += nbytes
        n_tensors += 1
        by_dtype[str(t.dtype)] = by_dtype.get(str(t.dtype), 0) + nbytes
    # safetensors 文件 = 头(JSON) + 各张量数据（按 8 字节对齐）
    return {
        "model_dir": model_dir,
        "disk_bytes": disk_bytes,
        "sum_numel_x_elem_size": total,
        "n_tensors": n_tensors,
        "by_dtype_bytes": by_dtype,
        "params_total": sum(t.numel() for t in tensors.values()),
        "note": "文件字节≈各张量数据之和+JSON头；账本规则'权重字节=参数量×每参数字节'"
                "在真实 fp32/BF16 权重上逐字节成立（对齐余量除外）",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results", "m7_measure.json"))
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("CUDA not available — measurement layer requires GPU", flush=True)
        return

    device = "cuda"
    out = {"torch": torch.__version__,
           "cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(0)}

    # 1) KV 公式逐字节验证：讲义算例 B=1,s=8192 与对照 B=2,s=8192、h_KV=1（MQA）
    out["kv_measure"] = {
        "lecture_case": measure_kv(32, 1, 8192, 8, 128, device),
        "batch2_control": measure_kv(32, 2, 8192, 8, 128, device),
        "mqa_control": measure_kv(32, 1, 8192, 1, 128, device),
        "mqa_batch2_control": measure_kv(32, 2, 8192, 1, 128, device),
    }

    # 2) 上下文/运行库常数开销
    out["context_overhead"] = measure_context_overhead(device)

    # 3) 分配器取整
    out["allocator_rounding"] = measure_rounding(device)

    # 4) 真实模型权重字节验证（4.4 训练产物）
    out["weight_bytes_real_model"] = measure_safetensors(
        os.path.join(HERE, "..", "..", "4_4", "models", "punct_best"))

    # 5) 估算 vs 实测 对照表（把实测常数项并入讲义主项）
    main_term_GB = 15.073741824          # 讲义：14GB 权重 + 1.073741824GB KV
    used_mib = out["context_overhead"]["driver_used_MiB"]
    out["ledger_vs_measured"] = {
        "ledger_main_term_GB": main_term_GB,
        "vram_budget_GB": 16.0,
        "ledger_headroom_GB": round(16.0 - main_term_GB, 6),
        "measured_idle_driver_used_MiB": used_mib,
        "note": "本机为 4GB 卡，driver_used 为本机实测值（含上下文/运行库/共享桌面），"
                "不可直接当作 16GB 卡的精确值；但'正余量(0.926GB)在计入上下文/运行库/"
                "激活后可能被消耗'这一讲义判断与本机实测的方向一致：空载即占用 %.1f MiB，"
                "占 4GB 总显存的 %.1f%%。"
                % (used_mib, 100 * used_mib / 4096),
        "batch2_ledger_GB": round(14 + 2.147483648, 6),
        "mqa_batch2_ledger_GB": round(14 + 0.268435456, 6),
        # h_KV=1 时 KV=2×32×2×8192×1×128×2=268,435,456B≈0.268GB（B=2 口径）
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
