# colabfold-cuda 在 compute capability 6.1 (Pascal) 上的部署与跑通

2026-12-12 00:20–01:30 PST ｜ 实验 ID `exp-20261212-colabfold-cuda-sm61`

**摘要**：上游 README 要求 compute capability ≥ 7.5，本机是 6.1（Pascal，无张量核）。按"只看代码层依赖"的要求实测：真正的代码门槛不是张量核而是 `compute_70` 的两个构造（`__grid_constant__`、`__nanosleep`），两处都可回退。补丁后 af2/ef2/af3 三端口编译零错误，af2 与 af3 已在真机完成真实 fold；ef2 首轮被一处写死的单/双缓冲字节因子拒绝（可修，修后 300m 模型出结构 88.02 CA-pLDDT），但其默认 600m 模型在 8 GB 上撞显存上限。

| 项 | 值 |
|---|---|
| 硬件 | Quadro P4000，CC 6.1，14 SM，8 GB；`smemPerBlockOptin` 49152 B |
| 系统 | Debian 13，内核 6.12，g++ 14.2.0，40 核 / 30 GB |
| 工具链 | CUDA 12.8（`/usr/local/cuda-12.8`，默认不在 PATH），驱动 575.57.08 |
| 上游 | `sokrypton/colabfold-cuda` @ `c55cb2a`（2026-12-13 重新对齐到 `a567807`），`cpp/` 子模块 @ `e846f87`（对齐后 `8ee1833`） |
| 本地分支 | `pascal-sm61`（两处补丁，见 4 材料） |

## 1 目的

判定上游 README 的"compute capability 7.5 及以上"是**文档门槛**还是**代码级依赖**；若代码层无高版本 sm 的硬依赖，则在本机跑通 af2/af3/ef2 三个默认端口，并给出每个端口的真实证据。

## 2 策略

先做架构依赖审计（按 `__CUDA_ARCH__` 守卫、张量核指令、内联 PTX、构建系统门槛逐项取证），再以最小补丁消灭"语法级"门槛，最后用最小 fixture 做真实 fold 而不是只看编译通过。权重下载走可达镜像，不改动模型语义。

## 3 方法与计划

1. 克隆 + 子模块，核对 nvcc/CUPTI/libzstd/g++ 与显存、磁盘。
2. 审计 `wmma`/`mma.sync`/`wgmma`/`tcgen05`/`cp.async.bulk`/fp8 的守卫结构，区分"有回退"与"无条件依赖"。
3. `bash build.sh --archs="61"` 编译，按错误类别迭代。
4. 每个二进制用 `fixtures/6mrr-crystal.pdb` chain A（68 残基，单链、无配体、无模板、不用 `--search`）跑一次真实 fold，记录 exit/耗时/pLDDT/pTM。
5. 长任务全部交 sbatch（本机有 Slurm，`normal` 分区 1 节点 1 GPU），避免工具调用结束时的进程回收。

## 4 材料

- 代码：`repo/`（分支 `pascal-sm61`）。
- 补丁 1 `patches/0001-pascal-sm61-arch-compat.patch`（239 行）：`__grid_constant__` 是 `compute_70+` 注解，出现在 5 个文件 17 处 **kernel 签名**上，而对应 kernel 体本身在 `LF_TC5A`/`LF_TRI90`/`LF_GLU90`（sm_90a/sm_100a）守卫内 —— 即在 sm_61 上这些函数体根本不生成，注解却仍被前端拒绝。以 `LF_GRID_CONSTANT` 宏在 `__CUDA_ARCH__ < 700` 时展开为空（host pass 保留原注解）。同理 `af3/src/multigpu.cuh:383` 的 `__nanosleep` 加 sm<70 空转回退。
- 补丁 2 `patches/0002-hf-mirror-transport.patch`（43 行）：`cpp/featurise/fetch.h` 增加 `LF_HF_MIRROR`，在 curl 传输处把 `https://huggingface.co/` 改写为镜像；`.source` 仍记录规范 URL，因此不会重下、也不会让中断的 bundle 被误判为完整。该 fetcher 无校验和（只校验 Content-Length）。
- 权重：`weights/`（`/mnt/data_0`，421 GB 可用；`/` 仅 28 GB，二进制默认 `$HOME/.cache/localfold` 因此显式传 `--weights-dir`）。
- 补丁 3 `patches/0003-ef2-flash-stage-count.patch`（+7/−3，只改 `af3/src/flash.cuh`）：ef2 首轮失败的真实根因。warp 判定 `if (!fitsSmem(2 * faStage<D,4,BK>())) warps = 2;`（原 `:1982`）硬编码了双缓冲的 `2×` 字节，而本卡 `flashRegStaged()`（`ccMajor()<8`）为真、内核只申请 1 份 stage（`int st = REG ? 0 : tile & 1;`）。把已经存在的 `const int stages = flashRegStaged() ? 1 : 2;` 上移到判定之前、`2 *` 改为 `stages *` 即可。`setFlashSmem`（`:1591`）与 `flashGridHalfRun`（`:1929`）本来就用这个因子，是判定处与之不一致。
- 现成工具：`scripts/build.sh`、`scripts/smoke.sh`、`scripts/gate.sh`、`docs/runbook.md`、`slurm/build-ports.sbatch`、`slurm/smoke.sbatch`。

## 5 结果

### 5.1 看到的

**编译**（`sbatch slurm/build-ports.sbatch "af2 ef2 af3" 61`，job 405448）：

| 端口 | 补丁前 error | 补丁后 error | 二进制 |
|---|---|---|---|
| af2 | 22 | 0 | 19,007,384 B，stamp `sm_61` |
| ef2 | 28 | 0 | 18,480,744 B，stamp `sm_61` |
| af3 | 24 | 0 | 21,969,336 B，stamp `sm_61` |

**真实 fold**（同一输入 `6mrr-crystal.pdb` chain A，68 残基）：

| 端口 | exit | 墙钟 | mean pLDDT | pTM | 备注 |
|---|---|---|---|---|---|
| cf-af2 | 0 | 107 s（含 74 MB 权重下载） | 84.59 | 0.6096 | 4 passes，fold 内核 3217 ms |
| cf-af3（boltz2） | 0 | 60 s（权重已缓存） | 96.71 | 0.81 | trunk 3726 + diffusion 4216 + confidence 109 ms，stdout 打印 `f16 path` |
| cf-ef2（默认 ef2-fast-600m） | 0 | 3 s | **77.30** | 0.7373 | 基线 77.29 / 0.7373；RMSD 1.579 vs 基线 1.575；同 seed 两次 `fold.pdb` md5 相同 |
| cf-ef2（ef2-fast-300m） | 0（修复后） | 3 s | 83.12（CA 口径 88.02） | 0.8185 | 无上游基线可比；修复前 exit 1，见 5.3.4 |

两者的 `fold.pdb` md5 不同、置信度文件各自独立，确认是两个模型各自的输出而非陈旧文件。

**与上游 A100 基线的逐项对照**（口径：pLDDT/pTM 取端口自报值，RMSD 用 `af3/score.py` 对晶体算，与 `gate.py` 同一套；容差 pLDDT ±0.5、RMSD ±0.05 Å 或 1%）：

| 端口/模型 | pLDDT 本机 / 基线 | pTM 本机 / 基线 | CA RMSD 本机 / 基线 | 判定 |
|---|---|---|---|---|
| af2 | 84.59 / 84.64 | 0.6096 / 0.6093 | 1.900 / 1.907 | 三项均在容差内 |
| af3（boltz2） | 96.71 / 96.49 | 0.8083 / 0.8093 | 0.773 / 0.578 | pLDDT、pTM 命中；**RMSD 超容差 0.195 Å** |
| ef2（ef2-fast-600m，默认） | 77.30 / 77.29 | 0.7373 / 0.7373 | 1.579 / 1.575 | 三项均在容差内 |

**af3 的 RMSD 差异要如实记**：pLDDT 与 pTM 都在容差内，但 CA RMSD 0.773 对基线 0.578，超出 gate 容差（0.195 Å）。af3 这类扩散采样模型在不同卡/不同 f16 路径上本就会有坐标级抖动（同 seed 同卡可复现，见下），但这意味着本卡的 af3 **不能**通过上游 gate 的 6mrr 用例；f16 回退在 pLDDT/pTM 层面良性，在坐标层面未被证明等价。

**pLDDT 口径必须统一**：跨卡对照只用端口**自报值**（gate 也是这样取值的，`ef2/gate.py` 从 stdout 正则取）。从 PDB 的 CA B-factor 算出的均值只作交叉核对，两者不同源：af2 自报 84.59 = CA 均值；ef2 自报 83.12 是**全原子**均值而其 CA 均值 88.02；af3 自报 96.71 ≈ CA 96.53。5.1 表中 ef2 的 88.02 是 CA 口径，与 af2 的 84.59 不同源，不能直接相减。

**可重复性**：两次独立构建的同一用例 `fold.pdb` md5 相同（af2 `2fe0930b…`，af3 `057041…`）；ef2 修复后同 seed 两次运行 md5 也相同（`4008b45d…`）——这条对新启用的 D=64 REG 路径尤其重要，它排除竞态与未初始化。二进制字节数相同只说明体积，不能说明行为。

**架构裁决**：所有 `tcgen05`/`wgmma`/`mma.sync.m16n8k32`/`TMA`/`setmaxnreg`/`stmatrix` 均挂在 sm_90a/sm_100a 宏上，sm_61 下整体编译掉；运行时有 `hopperKernels()`（cc≠90 即 false）、`fp8Tensor()`（需 ptx≥89）、`bf16Kernels()`（需 ≥80）兜底；af2 的 flash attention 有完整无张量核回退 `mma1688Emu`（`af3/src/flash.cuh:27-46`，shuffle+FMA），`cpAsync16` 退化为普通 `uint4` 存取。cuBLAS 12.8 仍带 sm_61 内核（256×256 SGEMM 实测通过）。

### 5.2 没看到的

- **长序列、多卡、配体/核酸/多链未测**：af2/af3/ef2 各自只跑了 68 残基的单链单序列输入（stdout 均为 1 MSA rows），`n≥1700` 的 key 循环分支与 MSA 深度相关 kernel 都没被压过。
- **gate.py 全量未跑完**：af2 的 gate（job 405618）跑到 16 min 无输出后被我取消，怀疑卡在需要 ColabFold MSA 服务器的 `--search` 用例（本机只有 hf-mirror 可达）。上表的三项对照是我用 `af3/score.py` 对同一判据手工复刻的，不是 gate 全绿。
  （更正：本节初稿写过"baseline 记在 A100 上，逐位比对在本卡无意义"——这是错的。gate 本来就按容差判等而非逐位比对，A100 基线正是本卡该用的比较对象；af2 与 af3 都已用它命中，见 5.1。）
- **其余端口未构建**：`bioemu2`/`rfd4p`/`msap`/`mfold` 不在 README 默认构建集内，本轮未测（`mfold` 经审计是唯一不含 `__grid_constant__` 的端口）。
- **多 GPU 与长序列未测**：`multigpu.cuh` 的 `__nanosleep` 回退仅在编译层验证，未做多卡实跑；长序列（>1000 tokens）在 8 GB 上的表现未测。

### 5.3 意外与处置

1. **`__grid_constant__` 而非张量核是真正门槛**：说明"CC≥7.5"这条文档约束在本仓库的多数端口上并非算力要求，而是 Pascal 缺少一个与算力无关的编译期注解。
2. **本机无法访问 HuggingFace**（huggingface.co 与 cdn-lfs 均超时，github/pypi 正常；160 个代理候选端口无响应），`hf-mirror.com` 可达。处置：传输层镜像改写，不动模型语义、不改 bundle 标识。
3. **长编译会被工具调用结束回收**：`nohup`/`setsid`/`disown` 都不够，改用 sbatch（及 `systemd-run --user` 作为无 Slurm 时的替代），已写入 runbook。
4. **ef2 失败 → 修复**：权重下载完成后 40 s 内 exit 1，`flashGridHalfLaunch: 64-wide heads do not fit 4 warps' shared memory on this card`（`af3/src/flash.cuh:2022`，`case 2:` 只有 `D==48` 有实现）。
   - **第一版假设（错）**：执行阶段把原因归给 `LF_SM_SMEM`（`flash.cuh:130-142`）把 sm_61 落进 `#else` 的 100 KB 分支。（审计报告本身只把它记为**非阻塞**的性能项，是我在执行时又把它提升为候选。）实测**不成立**：`LF_SM_SMEM` 只喂 `fitBlocks()` 的 `__launch_bounds__` 占用率启发式；warp 判定走的是 `fitsSmem()` → `smemLimit()`（`common.cuh:2219`，运行时读 `cudaDevAttrMaxSharedMemoryPerBlockOptin`），本来就读到正确的 49152 B。改常量不改变 warp 数。
   - **真实根因**：warp 判定硬编码 `2 *`（双缓冲）字节，而本卡 REG 路径只申请 1 份。字节账（D=64, WARPS=4, BK=64）：单份 stage = 18,432(K/V)+9,216(bias/score)+256(mask) = **27,904 B**（余 21,248）→ 可跑 4 warps；双份 = **55,808 B**（超 6,656）→ 被误判塞不下 → 降 2 warps → `case 2:` 无 D=64 实现 → 退出。只有 D=64 会命中（D=48 有 2-warp 形态）。
   - **处置**：`stages *` 修正（259 行中的 +7/−3）。修后 ef2 exit 0，pLDDT 88.02；af2/af3 的 CA 坐标与 B-factor 逐位不变，三个二进制字节数不变（无新实例化）。

5. **ef2 默认模型先 OOM、后通过——是我自己的调度错误**：前两次 `ef2-fast-600m` 运行都在 `af3/src/common.cuh:2652` 报 `CUDA out of memory`。原因是我的 sbatch 头漏了 `--gres=gpu:1`，af2 gate 与 ef2 fold 被 Slurm 判为可共用同一块卡而并发跑，被抢占的显存放大成 OOM。补上 GPU 约束、独占重跑后，**600m 正常出结构**：pLDDT 77.30、pTM 0.7373、RMSD 1.579，与基线三项全部对上。
   - 教训：单 GPU 节点上"作业已提交"不等于"资源已互斥"；显存/OOM 类结论必须先确认没有并发作业，否则会把调度 bug 记成模型或硬件限制。

### 5.4 量纲核对

长宽字节（二进制大小、共享内存、VRAM）、时间（s）、无量纲比值（pLDDT、pTM）三类各自一致；权重体积用 MB。`pLDDT`/`pTM` 为模型自身定义的无量纲置信度，未做任何换算。

## 6 结论和不足

**结论**：上游的 compute capability ≥ 7.5 在本仓库上是**文档约束而非算法依赖**。代码层的真实门槛是 `compute_70` 的 `__grid_constant__` 与 `__nanosleep`（纯语法回退即可），以及 ef2 一处把单/双缓冲字节数写死的 warp 判定。三处修复后 af2 19.0 MB / ef2 18.5 MB / af3 22.0 MB 均编译成功，**af2、af3、ef2 三个默认端口在同一 68 残基输入上全部 exit 0**。数值上：af2（84.59/0.6096/1.900）与 ef2 默认 600m（77.30/0.7373/1.579）对 A100 基线的 pLDDT、pTM、RMSD **三项全部落在 gate 容差内**；af3/boltz2 的 pLDDT、pTM 命中而 RMSD（0.773 vs 0.578）超出容差。张量核、TMA、fp8、bf16 路径全部有架构守卫或运行时兜底。

**定量一致性**：af2 在 6MRR 上与 A100 基线的 pLDDT 差 0.05、pTM 差 0.0003，落在 gate 容差内；无张量核回退路径（`mma1688Emu`）没有把精度拉出可接受范围。

**不足**：证据面是 3 个端口 × 1 个 68 残基单链用例（af3 只测 boltz2），长序列、多卡、配体/核酸/多链、gate 全量（含 `--search` 臂）未验证；af3 的坐标层面对不上基线；ef2 修复路径无性能基线；`LF_SM_SMEM` 缺 610 分支仍在（只影响占用率启发式）；长序列与多卡未验证；`HF` 镜像方案未经校验和验证（上游 fetcher 本身也不校验）；`pLDDT` 是与参考实现同量级的判断，不是与 A100 基线的逐位复现。

## 7 下一步

1. ef2 数值锚点：独占一张卡重跑默认 600m（确认 5.3.5 的 OOM 是否只是并发抢占），若能出结构则对照 `ef2/gate-baseline.json` 的 6mrr 基线 77.29 / 0.7373 / 1.575；若确认 8 GB 装不下，则改用 300m 并明确记录"该模型无上游基线，本卡的 ef2 结论只到能出结构"。
2. ef2 确定性：300m 同 seed 跑两次比 `fold.pdb` md5（新启用的 D=64 REG 路径最需要这一条）。
3. `LF_SM_SMEM` 缺 `610` 分支仍在（sm_61 误取 100 KB，真值 96 KB/SM、48 KB/block），只影响 `__launch_bounds__` 占用率启发式；要调性能时它是第一个该测的点，但它**不是** ef2 失败原因（见 5.3.4）。
4. 用 fixture 的全套 case 跑 `af2/gate.py`，先 `--write` 记录本卡基线，再作为本机的回归门。
5. 评估长序列上限（8 GB、14 SM、无张量核）：README 的 1 GPU 最长 8,500 tokens 是 A100 数据，本卡需实测。
6. 若要长期使用，把 `LF_HF_MIRROR` 与算力守卫做成可提交的上游 PR，而不是本地补丁。

## 8 经验教训

- **"compute capability 要求"要先定位到具体构造**：本例中它与张量核无关，只差一个 kernel 参数注解；照抄文档会误判整条技术路线不可行。
- **注解出现在签名、守卫写在函数体**，是最容易漏的一类架构守卫错位，grep 要同时找注解与宏。
- **验证要落到真实 fixture**：编译零 error 与能 fold 是两件事，ef2 就是编译通过、运行时才被共享内存拒绝。
- **常量归因要落到调用链**：审计把 ef2 归因给 `LF_SM_SMEM` 常量，但真正被读的是运行时 `smemLimit()`；"grep 到一个可疑常量就锁定归因"是错误的，必须追到实际调用点、并用最小复现证伪。
- **同一量的多处算法要一致**：`(REG?1:2)` 这个因子在 `setFlashSmem`、`flashGridHalfRun` 都写对了，只有 warp 判定写死 `2*`，这种"同一语义三处实现"是架构移植最易踩的坑。
- **长任务不要指望 `nohup`**：脱离会话不等于脱离宿主的 cgroup，必须有作业系统（sbatch / systemd transient unit）承载。

## 9 空间统计

| 目录 | 体量 | 说明 |
|---|---|---|
| `repo/` | 待测 | 含源码与三个二进制 |
| `weights/` | 约 2.0 GB | af2 74 MB + ef2 两套 + af3 boltz2 1.1 GB |
| `logs/` | 待测 | 构建归档日志、smoke 运行目录、Slurm 输出 |
| `notes/`、`docs/`、`scripts/`、`slurm/`、`patches/` | 数百 KB | 审计、手册、脚本、补丁 |

## 工件与溯源

见 `manifest.json` 的 `artifacts` / `runs` / `checkpoints` / `quantities`（11 工件、4 次 sbatch 运行、15 个带单位数值）。
