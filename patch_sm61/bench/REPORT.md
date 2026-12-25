# P4000 benchmark，按 `bench/references/REPRODUCE.md` 的口径

在 Quadro P4000（compute capability 6.1，14 SM，8 GB，CUDA 12.8）上重跑
`bench/references/scripts/ours_today.py` 的口径：**b512 单序列（`cases.json["b512"]`，512 aa，无模板），
4 次 trunk pass（`--recycles=3`），200 步扩散、1 个 sample**。

- **warm** = 同一进程 `--batch` 两行中的**第二次** `total N ms`（`fold 1: trunk … total N ms`）
- **e2e** = 全新进程、跑到保存结构，**跑两次取第二次**
- 卡上只有这个作业；桌面占约 944 MiB（`nvidia-smi` 基线）
- 二进制：`cf-af3` @ `fdcebb3` + `patch_sm61` 三个补丁（`sm_61` stamp）
- 权重：`weights/af3am-{af3,boltz2}`（`--weights-dir`）

原始记录：[`p4000-results.tsv`](p4000-results.tsv)；每模型 JSON：`boltz2.json`、`af3.json`；
脚本：`bench_repro_p4000.py`（运行：`python3 bench_repro_p4000.py boltz2 af3`）。

## P4000 实测

| model | warm s | e2e s | 峰值 MiB | trunk ms (4 passes) | diffusion ms (200 steps) | confidence ms | pLDDT | pTM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `--model=boltz2` | **658.9** | 659.15 | 7800 | 592 047 | 48 963 | 17 509 | 34.91 | 0.2128 |
| `--model=af3` | **509.5** | 508.37 | 7674 | 456 617 | 43 864 | 8 716 | 38.18 | 0.2558 |

两次 `--batch` 的 total：boltz2 658 945.7 / 658 899.4 ms；af3 507 823.6 / 509 542.2 ms。
e2e 两次：boltz2 658.96 / 659.15 s；af3 508.53 / 508.37 s。e2e ≈ warm（权重载入相对折叠可忽略）。

峰值为整卡 `nvidia-smi memory.used`（含桌面 ~944 MiB）：7800 / 7674 MiB，8192 MiB 的卡基本到顶。
阶段占比（boltz2）：**trunk 89.9%**、diffusion 7.4%、confidence 2.7%。

## A100 对照（仓库里同口径的数字）

`bench/references/RESULTS.md`（2026-12-09，"ours (cf-af3 main)" 一行）与 `af3/README.md` 的 speed 表（512 列）：

| model | A100 ours warm | A100 ours e2e | A100 原版（该模型自己的代码） |
|---|---:|---:|---:|
| boltz2 | 2.079 s | 2.86 s | 14.97 s（Boltz-2 with cuEquivariance） |
| af3 | 1.67 s | — | 6.85 s（AlphaFold 3, JAX） |

（af3 的 e2e 在 RESULTS.md 的 ours 行里没有给出，只有 warm。）

## A100 ↔ P4000 的比

| model | warm 比 (P4000/A100) | e2e 比 | 备注 |
|---|---:|---:|---|
| boltz2 | **316.9×** | 230.5× | |
| af3 | **305.1×** | — | |

## 折算：和原版在 A100 的表现比

原版在 A100 的 512-token 数值（上面表）：Boltz-2 **14.97 s**，AlphaFold 3 **6.85 s**。

**A. 直接比（我们的 P4000 vs 原版 A100）**

| model | 我们 P4000 | 原版 A100 | 比值 |
|---|---:|---:|---:|
| boltz2 | 658.9 s | 14.97 s | **慢 44.0×** |
| af3 | 509.5 s | 6.85 s | **慢 74.4×** |

**B. 用 A100→P4000 的 316.9× / 305.1× 折算原版到 P4000（假设同一缩放因子）**

| model | 原版 A100 × 比值 = 原版在 P4000 的估算 | 我们 P4000 | 我们相对该估算 |
|---|---:|---:|---:|
| boltz2 | 14.97 × 316.9 = **4744 s（79.1 min）** | 658.9 s | **快 7.20×** |
| af3 | 6.85 × 305.1 = **2090 s（34.8 min）** | 509.5 s | **快 4.10×** |

这两个"快 7.20× / 4.10×"恰好等于 A100 上的原版/我们（14.97/2.079 = 7.20，6.85/1.67 = 4.10）——
即折算后**相对优势不变**：把这张卡换成 P4000，我们相对原版的速度比与 A100 上相同，
绝对时间被无张量核 + 14 SM 放大了约 300 倍。

**C. 反方向的 sanity check**：我们 P4000 的 658.9 s ÷ 316.9 = 2.08 s = 我们 A100 的 warm —— 自洽。

## 为什么差 317×

- Pascal（cc 6.1）**没有张量核**：`f16` 的 `mma.sync` 走 `flash.cuh` 的 `< 750` 分支 —— warp shuffle +
  标量 FMA 的软件模拟（`mma1688Emu` / `ldsm*Emu`），`dev/af3.md:1898-1907` 在 A100 上实测该模拟路径
  trunk 10.7 s 对 0.47 s（~23×）。
- **SM 数 108 → 14（7.7×）**；显存带宽 1555 → 243 GB/s（6.4×）。
- **没有 bf16/FP8 张量 MMA**（需要 cc ≥ 8）：`pairStays16()` false → pair 全程 f32（`foldFits` 的 unfused
  惩罚系数 1.8×），`cp.async` 也不可用（sm_80+）。
- 23 × 7.7 ≈ 176×，再乘 1.8 ≈ 317× —— 与实测一致。卡跑满时 100% 利用率、51.7 W / 105 W 上限、1202/1708 MHz，
  不是功耗限制。
- 这一步来自硬件档次，不是移植质量：A100 上的相对速度（7.2× / 4.1× 原版）在 P4000 折算后保持不变。

## 口径与限制

- 只有一张 P4000、单次运行（每模型 warm 2 次取后、e2e 2 次取后）；A100 的数字取自仓库记录，未在同一日重测。
- A100 的 "ours" 数字来自 `bench/references/scripts/ours_today.py` 同口径；A100 原版数字来自
  `af3/README.md` speed 表（2026-11-30）/ `RESULTS.md`。
- P4000 的峰值 7800 MiB 已接近 8192 MiB 上限，只做了这一档输入（b512），没有做长度扫描（见 `docs/` 的
  benchmark 上限那节）。
- 折算 B 是假设"原版在 P4000 的相对缩放 = 我们在 P4000 的相对缩放"；原版（PyTorch/JAX）在本机没有跑。
