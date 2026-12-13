# 验证记录：sm_61 上的实测数字与复现步骤

实测时间 2026-12-12。被测状态 = `PINS` 的 pin + `patch_sm61/patches/` 三个补丁。

## 环境

| 项 | 值 |
|---|---|
| GPU | Quadro P4000，compute capability **6.1**，14 SM，8 GB，`smemPerBlockOptin` 49,152 B |
| 驱动 / 工具链 | 575.57.08 / CUDA **12.8**（`/usr/local/cuda-12.8`，不在默认 PATH） |
| 系统 | Debian 13，内核 6.12，g++ 14.2.0，40 核，30 GB |
| 调度 | Slurm，`normal` 分区 1 节点 1 GPU（作业必须 `--gres=gpu:1`） |
| 权重源 | `LF_HF_MIRROR=https://hf-mirror.com/`（该机 `huggingface.co` 与 `cdn-lfs` 均超时） |

## 构建

```bash
export PATH=/usr/local/cuda-12.8/bin:$PATH
bash build.sh --archs="61"          # 或 bash build.sh <port> --archs="61" 单端口
```

| 端口 | 补丁前 error | 补丁后 error | 二进制 | `.arch` stamp |
|---|---|---|---|---|
| af2 | 22 | 0 | 19,007,384 B | `sm_61` |
| ef2 | 28 | 0 | 18,480,744 B | `sm_61` |
| af3 | 24 | 0 | 21,969,336 B | `sm_61` |

补丁前 72 条 error 是 `__grid_constant__`（compute_70+），2 条是 `__nanosleep`。

## fold 结果

输入统一为 `fixtures/6mrr-crystal.pdb` chain A（68 残基，单链，无配体、无模板、不用 `--search`）。

```bash
export LF_HF_MIRROR=https://hf-mirror.com/
./cf-af2 --sequence=<6MRR 序列> --seed=0 --weights-dir=<dir> --out=af2.pdb
./cf-ef2 --sequence=<6MRR 序列> --seed=0 --weights-dir=<dir> --out=ef2.pdb      # 默认 ef2-fast-600m
./cf-af3 --sequence=<6MRR 序列> --seed=0 --model=boltz2 --weights-dir=<dir> --out=af3.pdb
python3 af3/score.py <fold>.pdb fixtures/6mrr-crystal.pdb     # 得到 "CA RMSD x A"
```

| 端口 / 模型 | pLDDT（自报） | pTM | CA RMSD | 基线（A100, `*gate-baseline.json`） | 判定 |
|---|---|---|---|---|---|
| af2 | 84.59 | 0.6096 | 1.900 | 84.64 / 0.6093 / 1.907 | 三项命中 |
| ef2 `ef2-fast-600m` | 77.30 | 0.7373 | 1.579 | 77.29 / 0.7373 / 1.575 | 三项命中 |
| af3 `boltz2` | 96.71 | 0.8083 | 0.773 | 96.49 / 0.8093 / 0.578 | RMSD 超容差 **0.195 Å** |
| ef2 `ef2-fast-300m` | 83.12（CA 口径 88.02） | 0.8185 | 1.697 | 无基线（gate 只在默认模型上有记录） | 不可比，仅作 reach |

**口径警告**：`pLDDT` 的跨卡对照只能用端口**自报值**。同一份 ef2 输出，自报 83.12 是**全原子**均值，
从 PDB 的 CA B-factor 算是 88.02；用错口径会把与基线的差从 5.8 夸大成 10.7。

时间参考（权重已缓存，GPU 独占）：af2 `passes 3206 ms`、af3 trunk 3726 + diffusion 4216 + confidence 109 ms、
ef2 trunk 463 + sampler 2051（138 steps）+ confidence 18 ms。首次运行另加权重下载（af2 74 MB、af3 boltz2 1.1 GB）。

## 可重复性

| 对比 | 结果 |
|---|---|
| 两次独立构建的 af2 `fold.pdb` | md5 相同 `2fe0930b…` |
| 两次独立构建的 af3 `fold.pdb` | md5 相同 `057041…` |
| ef2 修复后同 seed 两次 | md5 相同 `4008b45d…` |

md5 相同是"补丁未改变数值行为"的直接证据；**二进制体积相同不能说明行为**——`0003` 正是体积不变、行为改变。

## 两条踩过的坑（复现时最容易重犯）

1. **`--gres=gpu:1` 不是可选项**。漏掉时 Slurm 会在同一块卡上并发两个作业，被抢占的显存会让 8 GB 的
   model 报 `CUDA out of memory at af3/src/common.cuh:2652`。独占重跑后 `ef2-fast-600m` 正常出结构。
   显存/OOM 类结论必须先确认没有并发作业。
2. **`bash build.sh` 每次启动会清空 `/tmp/localfold-cuda-build.log`**。多端口连续构建时，必须先归档上一个
   端口的日志再编下一个，否则前一次的失败证据会被下一次启动抹掉。

## 未复现 / 未覆盖

- 长序列（单卡真正的高占用闸门是 `trunk.cuh` 的 `foldFits(tokens)`；`n≥1700` 是选多卡 sharded trunk 的分支，
  单卡走不到）、多卡、配体/核酸/多链、`ef2`/`af3` 的 gate 整跑、`mfold`/`msap`/`bioemu2`/`rfd4p` 的实跑。
  待跑项见 `docs/coverage-matrix.txt`。
- `af3` 的坐标层面等价性：pLDDT/pTM 命中而 RMSD 超容差，属未解问题，不要当成"已通过"。


## 覆盖重测（16 项，2026-12-12）

矩阵与每项的目的见 `docs/coverage-matrix.txt`；逐行原始数据在实验工作区的 `logs/coverage.tsv`。
判定口径与上面完全一致（pLDDT/pTM 取自报值，RMSD 用 `af3/score.py`，基线是 A100 的 `gate-baseline.json`）。

`python3 af2/gate.py --only=folds` 整跑结果：

```
6mrr                     RMSD 1.900  pLDDT 84.59  pTM 0.6096   ok
5caj                     RMSD 20.209 pLDDT 31.42  pTM 0.2062   MOVED
5caj-template            RMSD 0.218  pLDDT 97.25  pTM 0.9265   ok
1brs-multimer            RMSD 15.861 pLDDT 39.21  pTM 0.2062   MOVED
1brs-multimer-template   RMSD 0.272  pLDDT 95.58  pTM 0.8948   ok
6mrr-x12-monomer         RMSD 1.020  pLDDT 79.06  pTM 0.2370   MOVED
5caj-msa                 RMSD 1.817  pLDDT 95.88  pTM 0.9144   ok
# ok=4 moved=3 failed=0
```

**计数口径（容易误读）**：`gate.py` 只有四种判定 `ok` / `MOVED` / `FAILED:` / `NEW`，但它在源码里
`failed += not ok`，即 **MOVED 也计入它自己的失败数**，所以这次运行打印 `3 case(s) failed` 并 `exit 1`。
"硬失败 0"指没有 `FAILED:` 行（无崩溃、无空输出、无无法打分）。准确表述是：**7 个 case 中 4 个 ok、3 个
容差越界的 MOVED、0 个硬失败、进程退出码 1**。既不能说"三个 case 坏了"，也不能说"gate 全绿"。

三个 MOVED 都在"答案本身就不确定"的 case 上：

| case | 基线 RMSD | 本机 | 差 | 容差 | 说明 |
|---|---|---|---|---|---|
| `5caj` | 18.977 | 20.209 | +1.232 | ±0.19 | 无模板，未折叠答案（约 19 Å） |
| `1brs-multimer` | 16.16 | 15.861 | −0.299 | ±0.16 | 无模板，未折叠答案 |
| `6mrr-x12-monomer` | 0.943 | 1.020 | +0.077 | ±0.05 | 816 tokens，12 段串接、无 MSA |

反向证据更有说服力：**有模板或 MSA 的 case 全部 ok 且差 0.01–0.03 Å**（5caj-template、1brs-multimer-template、
5caj-msa、6mrr）。容差是相对量（1% of baseline），未定 case 的基线本身十几埃，1% 就有 0.16–0.19 Å，
而这类构象在这些卡之间摆动 1 Å 级是常态。

### 由此得到的两条新结论

1. **`boltz2` 的 RMSD 偏差是模型特有的**：af3 默认权重在 `af3-6mrr` 三项全中（87.76 / 0.7658 / 0.617
   vs 87.77 / 0.7653 / 0.616），而 boltz2 只在 RMSD 上偏离 0.195 Å。不要把这个偏差归给 sm_61 的算术。
2. **8 GB 的实际容量边界高于此前估计**：`6mrr-x12-monomer`（816 tokens）在 gate 里跑通（1489 s），
   `5caj A ×2`（522 tokens）单独跑也通过（501 s）。此前"8 GB 只够短序列"的说法是没测就下的结论。

### 重测时发现并修掉的一个测试工具 bug

第一轮覆盖结果里 `ef2-6mrr-300m` 与 `ef2-1tim-300m` 的 md5 与 600m 行完全相同——`coverage_run.py` 只在
`port == "af3"` 时追加 `--model=`，ef2 的 `--model=ef2-fast-300m` 被静默丢弃。修好后重跑：

| case | ef2 600m | ef2 300m |
|---|---|---|
| 6mrr | 77.30 / 0.7373 / 1.579 | 83.12 / 0.8185 / 1.697 |
| 1tim | 91.23 / 0.9568 / 1.285 | 89.31 / 0.9326 / 1.154 |

教训：**"两行数字一模一样"应当先怀疑参数没生效**，而不是当成"两个模型给出同样答案"。md5 对比是最快的判据。


## 折叠上限 benchmark（2026-12-12，26 个点，1 卡）

控制变量：6MRR chain A（68 aa，单链、无 MSA、无模板、无配体）同源串接 `--sequence=A:A:…`，N 份 = 68N tokens。
原始数据 `logs/bench.tsv` 与 `logs/bench/<key>/stdout.txt`（含 `--mem` 分阶段显存）；完整报告见本次实测工作区的
`logs/bench-summary.md`。

### 上限（两个量分开说）

| 端口 | 完成到 | 被接受但预算内没跑完 | 开始拒绝/OOM | 二进制自报上限 |
|---|---:|---:|---:|---:|
| af2（model_1_ptm） | **1088** tokens（3123 s） | 2448（峰值 7971 MiB） | **3264**（OOM） | 无此机制 |
| ef2（ef2-fast-600m） | **1088** tokens（261 s） | — | **2448** | **~2106 tokens** |
| af3（boltz2） | **544** tokens（776 s） | — | **1632** | **~1143 tokens** |

拒绝句是二进制自己算的显存账，比 OOM 干净：

```
2448 tokens do not fit this card: the fold needs ~6.6 GB of it and 5.0 GB is free - it folds up to ~2106 tokens
1632 tokens do not fit this card: the fold needs ~6.3 GB of it and 4.3 GB is free - it folds up to ~1143 tokens
```

**af2 没有 `foldFits`**（`af2/src/` 搜 `fits up to` 为空，只有 `ef2/src/ef2.cu:199`、`af3/src/trunk.cuh:538` 有），
所以它的上限只能从分配失败反推，粒度更粗。

### 时间标度 `t = a·n^k`

| 端口 | k | a | R² | 点数 |
|---|---:|---:|---:|---:|
| af2 | **2.43** | 1.18e-4 | 0.9983 | 6 |
| ef2 | **1.52** | 5.1e-3 | 0.9831 | 4 |
| af3 | **2.00** | 2.44e-3 | 0.9981 | 3 |

af2 的 k=2.43 落在 2 与 3 之间：attention 是 n²、triangle 更新是 n³，两者混合。**实际含义：长度翻倍，
af2 时间约 ×5.4**。ef2 的 1.52 说明它更接近按 token 线性。

只用**完成**的点拟合——超时点是时间的下界而非测量值，纳入会把 k 压低。

### 显存

| 端口 | 线性 vs 二次（RSS 比） | 说明 |
|---|---|---|
| af2 | 1.024 → 不可区分 | 这个范围分不开线性项与 n² 项 |
| ef2 | 0.988 → 不可区分 | 同上 |
| af3 | 1.279 → 偏线性 | 权重本身占主导（68 tokens 就 5.1 GB） |

### 一个必须记住的异常：更小的输入可能失败

**ef2 在 816 tokens OOM，而在 1088 tokens 完成**，且 816 的峰值（8037 MiB）**高于** 1088（7415 MiB）。
两次重跑复现同样数字。失败句点名了缓冲区：

```
out of device memory: scratch slot.6 (ftri.out) wants 0.68 GB; scratch holds 3.92 GB,
0.36 of 8.48 GB free, 0.17 of it the pool's idle pages (out of memory)
```

即该长度选出的 tile/warp 变体要的 scratch 比更长输入还大 —— 与 `0003` 同一族的 kernel-variant 选择问题，
不是卡的容量属性。**实践含义：把 816 tokens 当作"不可靠"而非"不可能"**；遇到这类 OOM 先试邻近长度，
不要据此宣布上限。
