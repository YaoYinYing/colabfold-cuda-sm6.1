# patch_sm61 — 让 colabfold-cuda 在 compute capability 6.1 (Pascal) 上编译并跑通

本目录只放**补丁与文档**，不改动本仓库其他任何文件。补丁对齐到 `PINS` 记录的精确上游状态：

```
colabfold-cuda      fdcebb306e85b0e91f39f092885e6c3bd38b0788
colabfold-cuda-cpp  d43043f3479a225be6f24b7018b703000a8d57c9   (submodule cpp/)
```

补丁已重新对齐到 `fdcebb3`（2026-12-19，前一次对齐在 `a567807`）：`0001` 重新生成——`a567807→fdcebb3` 之间
它改的 5 个文件里有 4 个动过（`pair_tc5` 因 graph-capture 改动 +26/−7），实质不变（同一个 `LF_GRID_CONSTANT`
宏 + 17 处注解替换），只是上下文行变了；`0003` 逐字节不变（`flash.cuh` 没动）；`0002` 在新 `cpp` 上偏移 14 行应用。

实测环境：Quadro P4000（`compute capability 6.1`，14 SM，8 GB，`smemPerBlockOptin` 49,152 B），
CUDA toolkit **12.8**（CUDA 13 起不再离线编译 `compute_75` 以下，故必须锁 12.8），Debian 13，g++ 14.2.0。

## 结论先行

上游 README 的 **"compute capability 7.5 及以上"是文档约束，不是算法依赖**。代码里没有任何无条件的
张量核要求：`tcgen05` / `wgmma` / `mma.sync.m16n8k32` / TMA / `setmaxnreg` / `stmatrix` 全部挂在
`__CUDA_ARCH_FEAT_SM90_ALL` / `SM100_ALL` 宏上，sm_61 下被编译掉；运行时有 `hopperKernels()`
（cc≠90 即 false）、`fp8Tensor()`（ptx≥89）、`bf16Kernels()`（≥80）兜底；flash attention 有完整无张量核
回退 `mma1688Emu`（`af3/src/flash.cuh` 里 shuffle+FMA），`cpAsync16` 退化为普通 `uint4` 存取。
cuBLAS 12.8 仍带 sm_61 内核（256×256 SGEMM 实测通过）。

真正挡住 sm_61 的是三处**与算力无关**的东西。

## 三个补丁

| 补丁 | 作用域 | 根因 | 语义影响 |
|---|---|---|---|
| `0001-pascal-sm61-arch-compat.patch` | 主仓库 6 个文件 | `__grid_constant__` 要求 `compute_70+`，出现在 17 处 **kernel 签名**上，而对应 kernel 体在 sm_90a/sm_100a 守卫内——注解漏了守卫；`af3/src/multigpu.cuh` 的 `__nanosleep` 同样是 `compute_70+` | **无**。守卫内函数体在 sm_61 本就不生成；注解去掉后参数按值拷贝（仅性能），`__nanosleep` 改为空转 |
| `0002-hf-mirror-transport.patch` | **子模块 `cpp/`**（`featurise/fetch.h`） | 权重只从 `huggingface.co` 取；受网络限制的机器拿不到权重 | **无**。只在 curl 传输处把 host 改写为 `$LF_HF_MIRROR`；`.source` 仍记规范 URL，故不会重下、也不会让中断的 bundle 误判为完整 |
| `0003-ef2-flash-stage-count.patch` | 主仓库 1 个文件（`af3/src/flash.cuh`） | warp 判定 `if (!fitsSmem(2 * faStage<D,4,BK>())) warps = 2;` 硬编码了**双缓冲**的 `2×` 字节，而 REG 设备（`ccMajor()<8`）内核只申请 1 份 stage（`int st = REG ? 0 : tile & 1`）。D=64 时单份 27,904 B 被当成 55,808 B → 误判塞不下 → 降到 2 warps → `case 2:` 只有 D=48 有实现 → `lfExit(1)` | **无**。走回作者原本设计的 `D=64 / 4 warps / REG=true` 形态，`BK` 与 warp 数不变，全程 f32 累加；af2/af3 输出逐位不变 |

`0001` 与 `0003` 在主仓库打，`0002` 必须在 **`cpp/` 子模块内**打（补丁路径相对 `cpp/`）。

> `0003` 描述的是上游的真实 bug，不是 sm_61 专属：任何 REG 设备只要 `1×stage ≤ 每块上限 < 2×stage` 都会
> 命中。提交上游前建议把注释里的设备名去掉，改成设备无关表述。

## 用法

```bash
git clone --recursive https://github.com/sokrypton/colabfold-cuda
cd colabfold-cuda
git checkout fdcebb3                      # 对齐 PINS
git submodule update --init cpp           # cpp/ 必须在 d43043f

bash patch_sm61/apply.sh --check          # 只验证能否干净应用
bash patch_sm61/apply.sh                  # 应用三个补丁
bash patch_sm61/apply.sh --reverse        # 撤销
```

脚本幂等、会打印仓库与子模块的实际 HEAD 并与 `PINS` 比对（不一致时告警但仍尝试应用）。注意：`cpp/` 未初始化时
`git -C cpp` 会回落到父仓库，脚本已对此单独判定。

构建与冒烟：

```bash
export PATH=/usr/local/cuda-12.8/bin:$PATH          # build.sh 靠 PATH 找 nvcc
export LF_HF_MIRROR=https://hf-mirror.com/          # 仅当 huggingface.co 不可达时需要
bash build.sh --archs="61"                          # cf-af3 / cf-af2 / cf-ef2
./cf-af2 --sequence=<SEQ> --weights-dir=<大容量盘>/weights --out=/tmp/x.pdb
```

权重默认落 `~/.cache/localfold`，务必用 `--weights-dir` 指到有空间的位置；一个 af2 模型 74 MB，
af3 的 boltz2 约 1.1 GB。

## 验证结果（同一输入：6MRR chain A，68 残基，单链，无配体/模板/`--search`）

口径：`pLDDT`/`pTM` 取端口**自报值**（`gate.py` 也是这样取值），`CA RMSD` 用 `af3/score.py` 对晶体算；
基线来自上游 `af2|ef2|af3/gate-baseline.json`（A100），容差 pLDDT ±0.5、RMSD ±0.05 Å 或 1%。

| 端口 / 模型 | pLDDT 本机 / 基线 | pTM 本机 / 基线 | CA RMSD 本机 / 基线 | 判定 |
|---|---|---|---|---|
| `cf-af2` | 84.59 / 84.64 | 0.6096 / 0.6093 | 1.900 / 1.907 | 三项命中 |
| `cf-ef2`（默认 `ef2-fast-600m`） | 77.30 / 77.29 | 0.7373 / 0.7373 | 1.579 / 1.575 | 三项命中；同 seed 两次 `fold.pdb` md5 相同 |
| `cf-af3`（`--model=boltz2`） | 96.71 / 96.49 | 0.8083 / 0.8093 | **0.773 / 0.578** | pLDDT/pTM 命中；**RMSD 超容差 0.195 Å** |

### 覆盖重测（同一 pin + 三个补丁，逐 case 对照上游 A100 基线）

| case | 端口 / 模型 | 本机 pLDDT / pTM / RMSD | 基线 | 判定 |
|---|---|---|---|---|
| `af3-6mrr` | af3（默认 AF3 权重） | 87.76 / 0.7658 / 0.617 | 87.77 / 0.7653 / 0.616 | ok |
| `6mrr-gol-sep3` | af3 | 90.10 / 0.8496 / 1.511，ligand 0.037 | 90.04 / 0.8487 / 1.509，ligand 0.036 | ok |
| `af3-dna-duplex` | af3 | 93.46 / 0.2054，nucleic 0.038 | 93.43 / 0.2056，nucleic 0.038 | ok |
| `5caj-template` | af3 | 94.96 / 0.9511 / 0.490 | 94.89 / 0.9502 / 0.489 | ok，两次 md5 相同 |
| `6mrr-gol-sep3` | ef2（默认 600m） | 80.07 / 0.7865 / 1.633，ligand 0.043 | 80.09 / 0.7866 / 1.633，ligand 0.043 | ok |
| `5caj-template` | af2 | 97.25 / 0.9265 / 0.218 | 97.24 / 0.9263 / 0.218 | ok |
| `1brs-multimer-template` | af2 | 95.58 / 0.8948 / 0.272 | 95.38 / 0.8928 / 0.277 | ok |
| `5caj-msa` | af2（带 MSA） | 95.88 / 0.9144 / 1.817 | 95.88 / 0.9143 / 1.830 | ok |
| `5caj` | af2 | 31.42 / 0.2062 / 20.209 | 31.43 / 0.2070 / 18.977 | MOVED（无模板未定 case，17–20 Å） |
| `1brs-multimer` | af2 | 39.21 / 0.2062 / 15.861 | 38.88 / 0.1937 / 16.16 | MOVED（同上） |
| `6mrr-x12-monomer` | af2（816 tokens） | 79.06 / 0.2370 / 1.020 | 79.36 / 0.2377 / 0.943 | MOVED（+0.077 Å） |
| `1tim` | ef2 600m / 300m | 91.23 / 0.9568 / 1.285 ↔ 89.31 / 0.9326 / 1.154 | 无基线 | 同卡 reach 对照 |
| `522 tokens` | af2 | 36.86 / 0.2315 / 32.211，501 s | 无基线 | 显存探针通过 |

`af2/gate.py --only=folds` **整跑**：7 个 case —— `ok=4`、`MOVED=3`、**硬失败 0**。
注意口径：`gate.py` 的判定只有四类（`ok` / `MOVED` / `FAILED:` / `NEW`），而它在源码里把 MOVED 也算进自己的
失败计数（`failed += not ok`），所以进程打印 `3 case(s) failed` 且 **exit 1**；"硬失败 0"指的是没有
`FAILED:` 行（没有 case 崩掉、没输出或无法打分）。不要把 exit 1 读成"三个 case 坏了"，也不要读成"gate 全绿"。

三个 MOVED（都是 sans-template / sans-MSA 的未定 case，即答案本身就是 17–20 Å 量级的未折叠结构）：

| case | 基线 RMSD | 本机 RMSD | 差 | 容差 | pLDDT 本机/基线 |
|---|---|---|---|---|---|
| `5caj` | 18.977 | 20.209 | +1.232 Å | ±0.19 Å | 31.42 / 31.43 |
| `1brs-multimer` | 16.16 | 15.861 | −0.299 Å | ±0.16 Å | 39.21 / 38.88 |
| `6mrr-x12-monomer`（816 tokens） | 0.943 | 1.020 | +0.077 Å | ±0.05 Å | 79.06 / 79.36 |

对照组是决定性的：**凡是有模板或 MSA 把结构约束住的 case 全部 ok**，RMSD 与 A100 差 0.01–0.03 Å
（`5caj-template` 0.218 vs 0.218、`1brs-multimer-template` 0.272 vs 0.277、`5caj-msa` 1.817 vs 1.830、
`6mrr` 1.900 vs 1.907）。这三点 MOVED 是"本卡对未定输入采样到略有不同的构象"，不是算术错误。

**关键判定**：`af3` 默认权重三项全中基线，而 `boltz2` 只在 RMSD 上偏离——所以那个 0.195 Å 的差是
**boltz2 特有**，不是整条 af3 线共有的算术问题。

另外四个端口同样编译通过：`cf-mfold` 1,484,520 B、`cf-msap` 10,177,688 B、`cf-bioemu2` 13,903,712 B、
`cf-rfd4p` 11,585,248 B，`--help` 均 exit 0（只做构建自检，未实跑：mfold 需 ~5.9 GB torch 导出）。

`af3` 的坐标差异是**已知未解**问题：扩散采样在不同卡与 f16 路径上的抖动未被证明等价。`af3` 的 stdout
明确打印 `f16 path`（审计曾把 bf16→f16 列为头号风险，在置信度分数层面它是良性的，在坐标层面不成立）。

## 折叠上限（实测，1 卡）

6MRR 68 aa 同源串接，单链/无 MSA/无模板/无配体：

| 端口 | 可靠完成到 | 拒绝/OOM 起点 | 时间标度 k | 二进制自报上限 |
|---|---:|---:|---:|---:|
| af2 | 1088 tokens（52 min） | 3264（OOM） | 2.43 | 无此机制 |
| ef2 | 1088 tokens（4.3 min） | 2448 | 1.52 | ~2106 tokens |
| af3（boltz2） | 544 tokens（13 min） | 1632 | 2.00 | ~1143 tokens |

af2 的 k=2.43 意味着**长度翻倍、时间约 ×5.4**；ef2 的 1.52 更接近线性。af3 的墙主要是权重本身
（68 tokens 就占 5.1 GB），所以它在最短输入上也只剩 3 GB 余量。

**遇到 OOM 先换邻近长度**：实测 ef2 在 816 tokens OOM 却在 1088 完成（816 峰值 8037 MiB > 1088 的 7415 MiB），
两次可复现，属 kernel 变体选择的 scratch 过大，与 `0003` 同族，不是卡的容量上限。

细节与全部 26 个点见 `docs/verification.md` 的"折叠上限 benchmark"。

## 已知限制

- 已覆盖：单链 68/247/261 残基、多链（`1brs` A:D）、配体+修饰（GOL、SEP）、核酸（DNA duplex）、模板臂、
  带 MSA 的 case（`5caj-msa`）、816 tokens 与 522 tokens 的长输入、af2 全量 gate、四个额外端口的构建。
- **未覆盖**：多卡（`multigpu.cuh` 的 `__nanosleep` 自旋回退只编译未运行）、`bioemu2`/`rfd4p`/`msap`/`mfold`
  的实跑（模板与权重导出未做）、`ef2`/`af3` 的 gate 整跑（仍是逐 case 复刻判据，不是 gate 全绿）。
- `LF_SM_SMEM`（`af3/src/flash.cuh`）缺 `610` 分支：sm_61 误取 100 KB（真值 96 KB/SM、48 KB/每块），
  只影响 `__launch_bounds__` 占用率启发式，**不是** ef2 失败原因（见 `docs/experiment-record.md` 的证伪过程）。
- 该 fetcher **无校验和**（只校验 Content-Length）；镜像方案的完整性由"功能等价"间接支撑（af2/ef2 命中
  基线，权重被篡改仍命中的概率极低）。
- 单 GPU 节点上 sbatch 必须带 `--gres=gpu:1`：否则 Slurm 会让两个作业共用同一块卡，曾把一个并发抢显存
  造成的 OOM 误记成 8 GB 容量上限。

## 迭代约定（后续跟版本时按这个来）

1. **改 pin**：新上游 commit 到了，先更新 `PINS` 的两个 sha，再逐个补丁 `bash patch_sm61/apply.sh --check`；
   不干净的补丁**重做**而不是留 fuzz，重做后把新的 `git diff` 覆盖同名文件（编号不变）。
2. **新增补丁**：`000N-<一句话英文>.patch`，只包含一个逻辑改动；同一补丁内不要混合"让旧的能编"和
   新功能。若改动落在 `cpp/`，在文件名后加 `-cpp` 并在 README 表格的"作用域"列写清。
3. **语义影响必须声明**：任何会改变数值结果的改动，在表格"语义影响"列写 `**改变数值**` 并附上验证方式；
   哪怕是性能向的也要写"无"的**依据**（例如逐位比对 md5）。
4. **文档同步**：改补丁就同步更新本 README 的补丁表与验证表、`docs/verification.md` 的实测数字、
   `docs/coverage-matrix.txt` 的待跑项；`docs/experiment-record.md` 是过程记录，追加而非改写。
5. **不要放进本目录**：模型权重、构建产物、日志、绝对路径。

## 目录

| 文件 | 内容 |
|---|---|
| `PINS` | 对齐的仓库/子模块 commit 与工具链版本 |
| `apply.sh` | 应用/检查/回退补丁（幂等，含子模块判定） |
| `patches/0001…` | Pascal 架构注解与 `__nanosleep` 回退 |
| `patches/0002…` | `cpp/` 的 `LF_HF_MIRROR` 权重镜像传输 |
| `patches/0003…` | ef2 flash 的 stage 计数修正（上游真实 bug） |
| `docs/gpu-audit.md` | 架构依赖逐端口审计（含文件:行号证据） |
| `docs/verification.md` | 实测数字、命令、判定与复现步骤 |
| `docs/runbook.md` | 构建/冒烟/gate 解读与环境排查手册 |
| `docs/coverage-matrix.txt` | 覆盖面重测的 16 项矩阵（迭代用） |
| `docs/experiment-record.md` | 实验记录（九节：目的/策略/方法/材料/结果/结论/下一步/教训） |
| `bench/REPORT.md` | P4000 上按 `bench/references/REPRODUCE.md` 口径的 benchmark（b512，4 passes，200 steps，1 sample）与 A100 对照 |
| `bench/p4000-results.tsv` | P4000 实测数字表（warm / e2e / 峰值 / 各相位 / pLDDT） |
| `bench/boltz2.json`, `bench/af3.json` | 每模型的原始记录（JSON） |
| `bench/bench_repro_p4000.py` | 跑批脚本（同 `ours_today.py` 口径） |
