# patch_sm61 — 让 colabfold-cuda 在 compute capability 6.1 (Pascal) 上编译并跑通

本目录只放**补丁与文档**，不改动本仓库其他任何文件。补丁对齐到 `PINS` 记录的精确上游状态：

```
colabfold-cuda      c55cb2a79f64b2ea147161318a724190a3f7f794
colabfold-cuda-cpp  e846f87bd27301402c6a243a04115c3fa46eabd1   (submodule cpp/)
```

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
git checkout c55cb2a                      # 对齐 PINS
git submodule update --init cpp           # cpp/ 必须在 e846f87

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

`af3` 的坐标差异是**已知未解**问题：扩散采样在不同卡与 f16 路径上的抖动未被证明等价。`af3` 的 stdout
明确打印 `f16 path`（审计曾把 bf16→f16 列为头号风险，在置信度分数层面它是良性的，在坐标层面不成立）。

## 已知限制

- 证据面是 **3 个端口 × 1 个 68 残基单链用例**，`af3` 只测了 `boltz2`。长序列、多卡、配体/核酸/多链在
  覆盖面重测矩阵（`docs/coverage-matrix.txt`）中排队，结果未回填。
- 所有 fold 的 `MSA rows` 都是 1（单序列模式），MSA 深度相关 kernel 未被压过。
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
