# sm_61 (Quadro P4000) 架构依赖与可运行性审计

- 项目根：`/mnt/data_0/software/colabfold_cuda`，仓库 `repo/`（`cpp/` 子模块 = sokrypton/colabfold-cpp）
- 仓库版本：`c55cb2a` (cpp at colabfold-cpp e846f87) — 审计当时的 pin；补丁已于 2026-12-13 重新对齐到 `fdcebb3` / `d43043f`
- 设备：Quadro P4000，compute capability **6.1**，14 SM，1792 CUDA core，8085 MiB，驱动 575.57.08
- 工具链：CUDA toolkit 12.8 (V12.8.61)，g++ (Debian 14.2.0-19) 14.2.0，Debian 13，40 核 / 30 GB
- 审计时间：2025-12-12（以下命令输出均为当次实测）
- 审计范围：只读取证。未修改 `repo/` 下任何文件；只写了本文件。

---

## 1. 结论摘要

### 裁决

**上游 README 的 `compute capability ≥ 7.5` 不是代码层面的真实门槛；但代码层面确实存在硬门槛，位置是 `compute_70`，而且与张量核无关。**

- 代码里所有张量核专有路径（`wgmma` / `tcgen05` / `mma.sync.m16n8k32` / TMA / `setmaxnreg` / `stmatrix`）
  都已被 `__CUDA_ARCH_FEAT_SM90_ALL` / `__CUDA_ARCH_FEAT_SM100_ALL` → `LF_90/LF_TC5A/LF_TRI90/LF_GLU90/LF_P8_DEVICE`
  正确编译期屏蔽，且都有主机侧运行时谓词（`ccOf()`、`hopperKernels()`、`fp8Tensor()`、`bf16Kernels()`、`fitsSmem()`）保证不会被启动。
  **这一层是干净的。**
- 真正的硬失败来自 **`__grid_constant__` 内核参数注解**（17 处签名，nvcc 强制要求 `compute_70` 或更高）
  与 **`__nanosleep`**（同样 70+）。这两处**位于 `LF_*` 守卫之外**（注解在 kernel 签名上，守卫只包住了函数体），
  所以在 sm_61 上守卫失效，编译直接报错。
- 这是**机械性**门槛而非算法性门槛：这 17 个 kernel 在 sm_61 上本来就不会被启动（函数体已被编译掉），
  因此注解在 61 上没有语义作用。移除/宏化它属于**原子可验证的最小改动**，但**属于改源码，须由主 agent 决定，本次未执行**。

### 逐端口裁决

| 端口 | sm_61 编译 | 阻塞原因（实测） | 备注 |
|---|---|---|---|
| `af3` (`cf-af3`) | **失败** | 24 errors：`__grid_constant__` ×(flash_tc5 4, pair_tc5 8, glu90 1) + `__nanosleep` ×1 | 传输闭包包含全部 4 个 blocker 头 |
| `af2` (`cf-af2`) | **失败** | 22 errors：`__grid_constant__` ×(flash_tc5 4, pair_tc5 8) | 经由 af3 的 flash 头引入 |
| `ef2` (`cf-ef2`) | **失败** | 28 errors：`__grid_constant__` ×(flash_tc5 4, pair_tc5 8, pair90 3, triin90 1, glu90 1) + `__nanosleep` ×1 | 阻塞最重 |
| `msap` (`cf-msap`) | 预期失败 | 同一组 blocker 头（pair90/triin90 + tc5） | 未单独编译；由 include 图判定 |
| `bioemu2` (`cf-bioemu2`) | 预期失败 | 同上 | 未单独编译；由 include 图判定 |
| `rfd4p` (`cf-rfd4p`) | 预期失败 | flash_tc5 + pair_tc5 | 未单独编译；由 include 图判定 |
| **`mfold` (`cf-mfold`)** | **通过** ✅ | 无 blocker（仅 5 个 include） | **实测编译成功，15 s** |
| `af2/src/fp8pair.cu` | **通过** ✅ | 辅助 TU | 实测成功，2.7 s |
| `af3/src/fp8pair.cu` | **通过** ✅ | 辅助 TU | 实测成功，2.7 s |
| `ef2/src/fp8tri.cu` | **通过** ✅ | 辅助 TU | 实测成功，2.7 s |

**唯一在 sm_61 上开箱可构建的产物是 `cf-mfold`。** 其余 6 个端口需要一处机械改动才可进入"能否跑对"的下一层验证。

---

## 2. 架构依赖审计明细（文件:行号证据）

### 2.1 张量核/高阶 ISA 的守卫架构（干净）

全部 20 处 `__grid_constant__` 与全部 `wgmma`/`tcgen05`/TMA/`setmaxnreg` 都挂在同一套宏机制上：

```
af3/src/flash_tc5.cuh:19   #if defined(__CUDA_ARCH_FEAT_SM100_ALL)
af3/src/flash_tc5.cuh:20   #define LF_TC5A 1
af3/src/flash_tc5.cuh:22   #define LF_TC5A 0
af3/src/glu90.cuh:23       #if defined(__CUDA_ARCH_FEAT_SM90_ALL)  -> LF_GLU90
ef2/src/triin90.cuh:15     #if defined(__CUDA_ARCH_FEAT_SM90_ALL)  -> LF_TRI90
af3/src/common.cuh:1935    #if defined(__CUDA_ARCH_FEAT_SM90_ALL)  -> hopperProbeK
```

`__CUDA_ARCH_FEAT_SM90_ALL` / `__CUDA_ARCH_FEAT_SM100_ALL` 只在 `sm_90a` / `sm_100a` 下由 nvcc 定义；
sm_61 下全部为 0，因此 `wgmma`(13, ef2/triin90+pair90)、`tcgen05`(37, af3/pair_tc5)、TMA `cp.async.bulk`、
`setmaxnreg`、`stmatrix` 全部被编译掉。运行时另有 `af3/src/common.cuh:1940 hopperKernels()`：

```
1940  inline bool hopperKernels() {
1941    if (ccOf() != 90) return false;                       // P4000 -> false
1942    cudaFuncAttributes a; CK(cudaFuncGetAttributes(&a, hopperProbeK));
1943    return a.maxThreadsPerBlock == 32;
1944  }
```

调用点：`ef2/src/triin90.cuh:486 tri90::use()`、`ef2/src/pair90.cuh:576 useTrans()`、`af3/src/glu90.cuh:237`、
`ef2/src/trunk.cuh:841`、`ef2/src/ef2.cu:146`。所以 Hopper/Blackwell 路径在 sm_61 上既编译不进也不会被调用。

### 2.2 精确的硬门槛一：`__grid_constant__`（compute_70+，17 处签名）

nvcc 报错原文（`/tmp/localfold-cuda-build.log`）：

```
src/../../af3/src/pair_tc5.cuh(111): error: __grid_constant__ annotation is only allowed for architecture compute_70 or later
```

全部 17 处（均位于 kernel **签名**，而非 `LF_*` 守卫内的函数体）：

| 文件:行 | 内核 |
|---|---|
| `af3/src/flash_tc5.cuh:238, 239` | `flashTc()` — 4 个 `CUtensorMap` 参数 |
| `af3/src/flash_tc5.cuh:595, 596` | `flashTcH()` — 4 个 |
| `af3/src/pair_tc5.cuh:111, 112` | `gridInTc()` |
| `af3/src/pair_tc5.cuh:354` | `triInTc()` |
| `af3/src/pair_tc5.cuh:608, 609` | `transTc()` |
| `af3/src/pair_tc5.cuh:848` | `gridOutTc()` |
| `af3/src/pair_tc5.cuh:988, 989` | `triOutTc()` |
| `af3/src/glu90.cuh:87` | `glu90K()` |
| `ef2/src/pair90.cuh:56` | `transIn90K()` |
| `ef2/src/pair90.cuh:271` | `triOut90K()` |
| `ef2/src/pair90.cuh:419` | `triOutG90K()` |
| `ef2/src/triin90.cuh:273` | `triIn90K()` |

守卫失效的机制（以 `pair90.cuh:270-272` 为证）：

```
270  template <bool ZB>
271  __global__ void __launch_bounds__(NTHR, 1) triOut90K(const __grid_constant__ OParams p) {   <-- 注解在此，未守
272  #if LF_TRI90                                                                                  <-- 只守了函数体
```

### 2.3 精确的硬门槛二：`__nanosleep`（compute_70+，1 处，无任何 `#if` 包裹）

```
af3/src/multigpu.cuh:383:    while (mine[t] < gen && !*f.abort) __nanosleep(64);
```

位于 `__global__ arriveAndWaitK(DevFlags f)`（`multigpu.cuh:372`）内，用于 `--multi`/多卡同步。
`af3/src/multigpu.cuh` 无任何 arch 守卫。af2/ef2/af3 三个 TU 都报此错。

### 2.4 张量核的"非张量核回退"—— 存在，且写得相当完整

这是本次审计最重要的正面结论：**flash attention 在 Pascal 上有显式的纯 FMA 回退实现**，
统一挂在 `__CUDA_ARCH__ < 750` 守卫下（该条件**包含 sm_61**）。

| 构造 | 原生要求 | 回退证据 |
|---|---|---|
| `mma.sync.m16n8k16` | sm_80 | `af3/src/flash.cuh:48-55` → `<750` 走 `mma1688Emu`（`flash.cuh:27-46`，shuffle 取数 + `fmaf`） |
| `mma.sync.m16n8k8` | sm_75 | `af3/src/flash.cuh:60-63`、`:73-80`（`mma16816` / `mma16816h`） |
| `ldmatrix` | sm_75 | `af3/src/flash.cuh:166-171`（`ldsm2`）、`:172-179`（`ldsm4`）、`:180-187`（`ldsm4t`），`<750` 走 `ldsm*Emu` |
| `cp.async` | sm_80 | `af3/src/flash.cuh:113-119`（`cpAsync16` → 普通 `uint4` load/store） |
| `cp.async.commit/wait` | sm_80 | `af3/src/flash.cuh:151-157`（`#if >= 800` 才发指令） |
| `ex2.approx.f16x2` | sm_75 | `af3/src/flash.cuh:243-249`（`<750` 走两次 `exp2f`） |
| `tanh.approx.f32` | sm_75 | `af3/src/common.cuh:2813`（`<750` 走 `f32` 展开） |
| 寄存器暂存（替 `cp.async`） | — | `af3/src/flash.cuh:123-126` → `LF_REG_STAGES 1` |

代码作者的注释明确把这段定位为 "Volta (sm_70) … without the tensor cores"，而守卫用的是 `< 750`，
因此 sm_61 与 sm_70 共用同一条无张量核路径。**af2 走的就是这条路径**（`flash.cuh:1-6` 注释、`--Strided` 变体
注明 "af2 runs it"）。

已核对、确认**已在守卫内**因而不构成 sm_61 风险的残留项：

- `af3/src/flash.cuh:1617-1632` fp8 MMA / `cvt.rn.satfinite.e4m3x2` → `LF_FP8_DEVICE`（`>=890 && CUDA>=12.4`）
- `af3/src/fp8kern.cuh:24-68`、`:46-54` → `>=890 && >=12.4`
- `af3/src/fused256.cuh:601`、`af3/src/triingemm.cuh:212`、`rfd4p/src/triout.cuh:82` → `__CUDA_ARCH__ < 890`
- `af3/src/trunk.cuh:2107`、`msap/src/swiglu.cuh:12`、`af2/src/outln.cuh:26`、`af2/src/structure.cuh:32` → `< 800`
- `ef2/src/atoms.cuh:372,381,392,406`、`ef2/src/transf8.cuh:27`、`bioemu2/src/net.cuh:234` → `< 750` / `>=800`
- `ef2/src/fp8tri.cu:24-53`、`af2/src/fp8msa.cuh:222` → `>=890 && >=12.4`

**已实测证伪的"疑似风险"**：`af3/src/fp8kern.cuh:43,57,61,65` 与 `ef2/src/fp8tri.cu:43,56` 存在
**无守卫**的 `ldmatrix` / `mma.sync.m16n8k16` / `tanh.approx.f32`。它们虽无守卫，但都是未引用的
`__device__ __forceinline__`（调用点全在 `LF_P8_DEVICE` / `LF_T8_DEVICE` 内），nvcc 在 PTX 生成前即剔除。
实测对照：

```
$ nvcc -O1 -std=c++17 -arch=sm_61 -c src/fp8tri.cu -o /tmp/w/fp8tri.o
  -> 仅 #177-D "declared but never referenced" 警告，EXIT=0，产出 45664 B 对象
$ nvcc ... -c src/fp8pair.cu -o /tmp/w/af3fp8pair.o          (af3)
  -> EXIT=0，产出 61280 B 对象
```

故 **`fp8kern.cuh` / `fp8tri.cu` 的裸指令不构成 sm_61 阻塞**。（注意：这是"当前无调用者"的结果，
不是这些指令在 sm_61 上合法。若将来在 `LF_*` 之外被引用，会立刻变成硬错误。）

---

## 3. 构建系统门槛清单

### 3.1 没有 CMake / Makefile

```
$ find repo -name CMakeLists.txt -o -name Makefile -o -name '*.mk' -o -name meson.build   ->  (空)
```

`build.sh`（14927 B，194 行）是**唯一**构建入口，直接调 `nvcc`。因此"CMakeLists 里的 arch 判断"一类问题不存在，
需审的只有 `build.sh` 本身。

### 3.2 `build.sh` 对 arch 的处理：无任何下限检查，`sm_61` 会被原样接受

```
build.sh:46   cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')"
build.sh:47   arch="sm_$cc"; [ "$cc" = 100 ] && arch=sm_100a
build.sh:48   [ "$cc" = 90 ] && arch=sm_90a
build.sh:49   archflags="-arch=$arch"
build.sh:39   for a in $archs; do
build.sh:40     case "$a" in *[!0-9a]*|'') echo "--archs= takes compute capabilities ..."; exit 1 ;; esac
```

- 在 P4000 上 `compute_cap` = `6.1` → `cc=61` → `arch=sm_61` → `-archflags="-arch=sm_61"`。**不拒绝、不警告。**
- `--archs=` 的校验只排除非字母数字字符，`--archs="61"` 合法；展开为
  `-gencode arch=compute_61,code=sm_61 -gencode arch=compute_61,code=compute_61`（`build.sh:54-55`）。
- 没有 `-Wno-deprecated-gpu-targets`，因此每个 TU 会有 1 条弃用警告（不影响退出码，见 §4.1）。
- 实际编译/链接命令（`build.sh:175`、`:183`）：
  ```
  nvcc -O1 -std=c++17 <archflags> --split-compile 0 --default-stream per-thread -c src/<port>.cu
  nvcc <archflags> *.o ... -lcublas -lcublasLt -ldl -o cf-<port>.building
  ```
- 编译单元清单（`build.sh:171-174`）：主 `src/<port>.cu` + `src/` 下其余 `.cu`；
  `msap|bioemu2` 追加 `ef2/src/fp8tri.cu`；`af2` 追加 `omm/relax/relax_lib.cu`。
- 就绪判定用 stamp = `"$arch $rpath $cupti $defines" + 源码 sha256`（`build.sh:160`），换 arch 会重编。

### 3.3 已观测的真实构建结果（父 agent 的 `bash build.sh --archs=61`）

```
$ grep -E "FAILED|built |errors detected" /tmp/localfold-cuda-build.log
138:22 errors detected in the compilation of "src/af2.cu".
139:FAILED af2 for sm_61
279:28 errors detected in the compilation of "src/ef2.cu".
280:FAILED ef2 for sm_61
417:24 errors detected in the compilation of "src/af3.cu".
418:FAILED af3 for sm_61
451:built rfd4p-featurise
452:built the featurisers
$ ls repo/cf-*   ->  No such file or directory
```

错误分类（74 条 error，去重后 35 个 site）：

| 错误 | 次数 |
|---|---|
| `__grid_constant__ annotation is only allowed for architecture compute_70 or later` | 72 |
| `identifier "__nanosleep" is undefined` | 2 |

结论：`build.sh` 的 arch 逻辑本身**不是**阻塞点；阻塞点全在源码的 kernel 签名。

### 3.4 各端口包含 blocker 头的传递闭包（脚本解析 `#include "..."`）

```
af3/src/af3.cu         includes 45 files; blockers: flash_tc5, glu90, multigpu, pair_tc5
af2/src/af2.cu         includes 39 files; blockers: flash_tc5, pair_tc5
ef2/src/ef2.cu         includes 44 files; blockers: flash_tc5, glu90, multigpu, pair_tc5, pair90, triin90
msap/src/msap.cu       includes 25 files; blockers: flash_tc5, pair_tc5, pair90, triin90
bioemu2/src/bioemu2.cu includes 36 files; blockers: flash_tc5, pair_tc5, pair90, triin90
rfd4p/src/rfd4p.cu     includes 48 files; blockers: flash_tc5, pair_tc5
mfold/src/mfold.cu     includes  5 files; blockers: NONE          <-- 唯一干净
af2/src/fp8pair.cu     includes  3 files; blockers: NONE
af3/src/fp8pair.cu     includes  3 files; blockers: NONE
ef2/src/fp8tri.cu      includes  2 files; blockers: NONE
```

包含关系链（供定点修改参考）：`flash.cuh:1857` / `glu90.cuh:20` / `pair_tc5.cuh:12` / `fusedtriangle.cuh:1874`
→ `flash_tc5.cuh`；`fusedtriangle.cuh:1874` → `pair_tc5.cuh`；`trunk.cuh:212` → `pair90.cuh` → `triin90.cuh`；
`pairtrack.cuh:1337` → `glu90.cuh`。

---

## 4. 环境核对结果

### 4.1 nvcc / 编译链

```
$ which nvcc                ->  nvcc: command not found        (默认 PATH 无 CUDA)
$ echo $PATH                ->  /usr/local/bin:/usr/bin:/bin:/usr/games
$ /usr/local/cuda-12.8/bin/nvcc --version
  Cuda compilation tools, release 12.8, V12.8.61   Built on Wed_Jan_15_19:20:09_PST_2025
```

**前置条件：`build.sh` 依赖 PATH 里有 nvcc**（`build.sh:61` `command -v nvcc`；缺失时 `build.sh:62-64`
直接 `exit 1` 报 "nvcc not found"）。本次父 agent 的构建成功找到 nvcc（否则不会产生编译错误），
但我这个 shell 的默认 PATH 不含它 —— **任何复现都必须先 `export PATH=/usr/local/cuda-12.8/bin:$PATH`**。

`-arch=sm_61` 是否被拒：**没有被拒**。实测最小见证（见 4.4）只得到一条弃用警告：

```
nvcc warning : Support for offline compilation for architectures prior to '<compute/sm/lto>_75'
will be removed in a future release (Use -Wno-deprecated-gpu-targets to suppress warning).
```

> ⚠ 该警告是**前瞻性风险**：CUDA 13 将移除 <75 的离线编译。`build.sh` 注释与 README 都写"12.x or 13.x"，
> 对本机而言 **13.x 不可用**，必须锁定 12.8。

### 4.2 cuBLAS 对 sm_61 的支持：**仍带 sm_61 内核，实测通过**

```
$ ls -la /usr/local/cuda-12.8/lib64/libcublas.so.12.8.3.14        (存在)
$ ls -la /usr/local/cuda-12.8/lib64/libcublasLt.so.12.8.3.14      (存在，781 MB)
```

功能性判据（比列举 cubin 更强）：编 sm_61 程序跑 256×256 SGEMM：

```
cublasCreate=0  sgemm=0  sync=no error(0)  C[0]=256 (expect 256)
```

即 cuBLAS 12.8 在 P4000 上能真实创建 handle、选核、执行并给出正确结果。
**cuBLAS 不是阻塞点。**

### 4.3 CUPTI / libzstd / g++ / curl / gzip

| 项 | 结果 | 判定 |
|---|---|---|
| CUPTI 头 | `/usr/local/cuda-12.8/extras/CUPTI/include/cupti.h` 存在（4697 B） | ✅ 与 `build.sh:62` 的查找路径一致 → `cupti=(-I/usr/local/cuda-12.8/extras/CUPTI/include)` 会自动命中 |
| libzstd | `/usr/lib/x86_64-linux-gnu/libzstd.so.1.5.7` + `.so` 符号链接；头 `/usr/include/zstd.h` | ✅ README 要求满足 |
| g++ | `g++ (Debian 14.2.0-19) 14.2.0` | ✅ 实测 host 侧编译成功（`built the featurisers`）。仅有 `-Wstringop-overflow` 警告，来自 `cpp/featurise/inchi_canon.h:629/714` 的内联，属误报级别，未中断构建 → **g++14 无已知不兼容** |
| curl | `curl 8.14.1`（含 zstd 1.5.7） | ✅ |
| gzip | `gzip 1.13` | ✅ |
| cmake | `/usr/bin/cmake`（存在但本仓库不用） | 无关 |

### 4.4 设备能力实测（决定性的显存/共享内存预算）

```
$ /usr/local/cuda-12.8/extras/demo_suite/deviceQuery   ->  Result = PASS
  CUDA Driver Version / Runtime Version   12.9 / 12.8
  CUDA Capability Major/Minor             6.1
  Total global memory                     8085 MBytes
  Multiprocessors                         14
  Max threads per multiprocessor          2048
  Total shared memory per block           49152 bytes
  Registers available per block           65536
  L2 Cache Size                           2097152 bytes
```

自编 sm_61 程序读到（含 opt-in 上限）：

```
name=Quadro P4000 cc=6.1 SM=14 smemPerBlock=49152 smemPerBlockOptin=49152
smemPerSM=98304 regsPerBlock=65536 L2=2097152
```

🔴 **`smemPerBlockOptin` 只有 49152 B（48 KB），不是常见的 96 KB。**
每 SM 有 96 KB，但**每 block 上限就是 48 KB**，无法通过 `cudaFuncSetAttribute` 抬高。
这对本仓库影响很大，因为代码在 48 KB 之上还有一档布局：

- `ef2/src/fused256.cuh:16`  `TRI_IN256_SMEM = 128*(256+8)*2 = 67584 B`（66 KB）→ `fused256Big()` 在 48 KB 上为 false
- `ef2/src/fused256.cuh:21-24` 备有 T4 形态 `TRI_IN256_T4/TRANS_UP256_T4/TRI_OUT256_T4`，`fused256Fits()` 二级判定
- 运行时分派走 `af3/src/common.cuh:2219 smemLimit()` → `cudaDevAttrMaxSharedMemoryPerBlockOptin`（**运行时真值**，正确）

也就是说共享内存这一层**设计上是对的**（运行时自测而非假设），但会持续落到较慢的 T4 形态。

⚠ **一处确切的常量缺陷（非阻塞，仅影响占用率启发式）**：`af3/src/flash.cuh:129-142` 的
`LF_SM_SMEM` 表没有 `610` 分支，sm_61 落入 `#else // 86, 89, 120, 121` → **返回 100 KB**，
而真实每 SM 是 96 KB、每 block 是 48 KB。该值只喂给 `fitBlocks()`（`flash.cuh:148-151`）去定
`__launch_bounds__` 的最小 block 数，因此后果是寄存器上限被压得过低（潜在 spill/降速），
**不是编译错误，也不是运行错误**。属性能问题，可在 unblock 后单独测量。

### 4.5 磁盘与权重预算

```
$ df -h /
/dev/sdb2       221G  183G   28G  88%  /
$ df -h /mnt/data_0
/dev/nvme0n1p1  469G   44G  421G  10% /mnt/data_0
$ echo $HOME     -> /home/<user>      (落在 / 上，仅 28 G 可用)
$ du -sh ~/.cache/localfold   -> (不存在)
```

权重体量（`README.md:55-58`，逐条摘录）：

| 模型 | 磁盘 |
|---|---|
| 一个 AlphaFold 2 模型 | 74-117 MB |
| ESMFold2 默认模型 | ~350 MB |
| AlphaFold 3 系模型 | 约下载量的 2×（下载 290-800 MB） |
| Chai-1 的 ESM2 语言模型 | 额外 ~5 GB |
| ESMFold2 两个大模型 | 额外 ~6.5 GB |
| BioEmu2 | ~1 GB |
| RFD4-Proteina | ~470 MB |
| **MarinFold (mfold)** | **~5.9 GB float32**（`mfold/README.md:160`） |

结论：**默认落在 `~/.cache/localfold`（`/`，只剩 28 G）虽能装下最小路径，但没有余量**；
af2 + ef2 最小模型合计 <0.5 GB，可以接受；但只要碰 Chai-1(+5 G) 或 ESMFold2 大模型(+6.5 G) 就会把根分区推到 ~90%+。
**建议一律 `--weights-dir=/mnt/data_0/software/colabfold_cuda/weights`**（421 G）。
（`--weights-dir` 对每个二进制都支持：`af2/README.md:87`、`ef2/README.md:116`、`rfd4p/README.md:171`、
`CLAUDE.md:26`；默认值定义在 `cpp/featurise/fetch.h:110-115`。）

### 4.6 显存预算（8 GB）

- `af2`：README 未给显存数字；其 flash 路径已适配 48 KB 共享内存 / 无 `cp.async` 的形态（`flash.cuh:123-126`
  `LF_REG_STAGES`、`:262-269` 注释提到 T4 的 64 KB），说明作者把"小显存小共享内存"当作一等目标。
  AF2 单模型权重仅 74-117 MB，8 GB 对最小模型够用；真正的约束是**激活**在长序列上的平方增长，需用短序列验证。
- `ef2`：默认模型 ~350 MB。`fp8Tensor()` 要求 ptxVersion ≥89（sm_61 → false），`bf16Kernels()` 要求 ≥80
  （sm_61 → false），两者都会退到 16 位/32 位路径 —— 权重不放大，**显存压力不增，但算力大增**。
- `mfold`：5.9 GB 权重。`mfold/README.md:141` 明确"**MOST OF A COLD RUN IS THE WEIGHT FILE, NOT THE MODEL**：
  5.9 GB of float32 read at 14.2 GB/s"，说明它**流式读权重**而非常驻显存 → 8 GB 可行，
  但 P4000 只有 192 GB/s 显存带宽 / PCIe Gen3，实际吞吐会显著低于 A100 的测算。

**显存裁决：8 GB 对 af2/ef2/mfold 的最小模型足够；真正的瓶颈是算力与带宽（无张量核、14 SM、PCIe Gen3），
不是容量。** 该结论限定于短序列（≤ 200-300 aa）与小 batch，未在本机实测。

---

## 5. 最小可跑通路径建议

### 5.1 立即可行（零源码改动）：`cf-mfold`

这是**唯一**在 sm_61 上开箱可构建的二进制，已实测编译通过：

```
$ cd repo/mfold && nvcc -O1 -std=c++17 -arch=sm_61 --split-compile 0 \
      --default-stream per-thread -c src/mfold.cu -o /tmp/w/mfold.o
  -> EXIT=0, 708944 B, 15 s（仅 1 条弃用警告）
```

- 二进制：`cf-mfold`（`bash build.sh mfold`）
- 最小输入：`./cf-mfold --seq=MKFLVLLFNILCLFPVLAADNHGVGPQGAS`（`mfold/README.md:21` 的官方最小序列，29 aa）
- 产出：`mfold-out/contacts.json` + `mfold-out/score.npy`
- **前置成本较高**：权重需 `python3 dev/tools/export_mfold.py` 导出，依赖
  `pip install torch numpy safetensors huggingface_hub`（`mfold/README.md:17`），下载 ~5.9 GB
- 价值：能证明"Pascal 上真实跑通该仓库的原生 CUDA 内核"，但 **mfold 是最轻的端口**（只含 GEMM + SwiGLU），
  不能证明 trunk/flash 路径可用

### 5.2 推荐路径（需一处机械改动，由主 agent 决策）

要让 `cf-af2` / `cf-ef2` / `cf-af3` 进入"能否跑对"的验证，只需把 `__grid_constant__` 与 `__nanosleep` 在
`< 700` 时降级。**这两个改动在语义上对 sm_61 是 no-op**：受影响的 17 个 kernel 的函数体都已在 `LF_*` 内被编译掉，
本来就不会启动。**建议形态（未执行，仅记录）**：

1. 在 `af3/src/common.cuh` 加一次宏定义（紧随现有 `LF_*` 机制）：
   ```c
   #if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
   #define LF_GRID_CONST __grid_constant__
   #else
   #define LF_GRID_CONST
   #endif
   ```
   *注意：签名的 host pass 里 `__CUDA_ARCH__` 未定义，故必须用 `!defined` 放行，否则 host pass 也丢注解。*
2. 把 17 处签名里的 `__grid_constant__` 换成 `LF_GRID_CONST`（行号见 §2.2）。
3. `af3/src/multigpu.cuh:383` 的 `__nanosleep(64)` 包一层 `#if __CUDA_ARCH__ >= 700`，
   否则退化为空循环（该内核只在多卡/`--multi` 用到，单卡不影响）。

建议**先只改 af2**（22 errors，改动面最小 = 12 处注解 + 1 处 nanosleep）验证整条链，再推到 ef2/af3。

### 5.3 unblock 之后的下一层风险（已定位，未验证）

按可能性排序，这些必须在"编译通过"之后单独验证，**不能因为编译通过就宣称可用**：

1. 🔴 **`af3` / `ef2` 的 bf16 contraction 走 cuBLASLt**：`af3/src/tricontract.cuh:37,69-70` 以
   `CUDA_R_16BF` + `CUBLAS_GEMM_DEFAULT_TENSOR_OP` 调 `cublasGemmStridedBatchedEx`。bf16 GEMM 需要 sm_80，
   在 sm_61 上预期返回 `CUBLAS_STATUS_NOT_SUPPORTED`。
   缓解证据：`bf16Kernels()` 是"按编译产物判定"的（`common.cuh:1947` 读 `fp8ProbeK` 的 `ptxVersion >= 80`，
   sm_61 构建下必为 false），且 `af2/src/af2.cu:498` 明确 `MSA16_HALF = !bf16Kernels()` → 退回 f16。
   **但 af3/ef2 的 trunk 是否同样整体退回 f16/f32 尚未确认**，这是 unblock 后的第一优先验证点。
   注意：若被迫从 bf16 降到 f16，属**精度变化**，须由主 agent 决定而非我静默切换。
2. 🟠 **共享内存落档**：48 KB 上限使 `fused256Big()` 恒 false，长期走 T4 形态；`LF_SM_SMEM` 对 610 误报 100 KB
   （§4.4），可能引起寄存器 spill。
3. 🟠 **算力现实**：P4000 无张量核、14 SM、192 GB/s。flash attention 走 `mma1688Emu`（shuffle+FMA 模拟），
   作者自己注释该路径在 Volta 上"不内联，device code 曾增长约 50x，cicc 编译超过 35 分钟"（`flash.cuh:24-26`）。
   **预计编译时间会很长**，且运行速度相对 A100 会低一到两个数量级。这是"能跑"与"有用"之间的主要差距。
4. 🟡 `hopperKernels()`/`fp8Tensor()`/`tri90::use()` 等均已正确返回 false，Hopper/Blackwell 路径不会被误启动（已核）。

### 5.4 明确不建议的做法

- ❌ 用 CUDA 13.x 构建：<75 离线编译将被移除（§4.1）。
- ❌ 把权重放默认 `~/.cache/localfold`：`/` 只剩 28 G，任何中大型模型都会把它推满。
- ❌ 以"`cf-mfold` 跑通"推断 af2/ef2/af3 可用：三者走的代码路径完全不同（mfold 只有 GEMM+SwiGLU）。

---

## 6. 建议的下一步精确命令

```bash
# 0) 环境前置（每个新 shell 都要做，build.sh 靠 PATH 找 nvcc）
export PATH=/usr/local/cuda-12.8/bin:$PATH
nvcc --version && nvidia-smi --query-gpu=name,compute_cap --format=csv

# 1) 零改动验证：只构建唯一可用的 mfold（约 15 s 编译 + 几分钟链接）
cd /mnt/data_0/software/colabfold_cuda/repo
bash build.sh mfold --archs=61
ls -la cf-mfold

# 2) 复现本次平台判据（2.7 s，确认 cuBLAS/内核在 sm_61 上真能跑）
ls /tmp/w/w61 && /tmp/w/w61        # 或按 §4.4 重新编译

# 3) 若要推进 af2/ef2/af3：先只做 af2 的最小 unblock（需主 agent 授权改源码）
#    - af3/src/common.cuh 增加 LF_GRID_CONST 宏（形态见 §5.2）
#    - 替换 12 处签名注解：flash_tc5.cuh:238,239,595,596 / pair_tc5.cuh:111,112,354,608,609,848,988,989
#    - 守卫 multigpu.cuh:383 的 __nanosleep
#    然后：
bash build.sh af2 --archs=61 2>&1 | tail -30
grep -E "error|FAILED" /tmp/localfold-cuda-build.log | head -20

# 4) 编译通过后，第一件要查的是 bf16 contraction 的运行时分派（§5.3-1）
cd /mnt/data_0/software/colabfold_cuda/repo && ./cf-af2 --sequence=<短序列> \
    --weights-dir=/mnt/data_0/software/colabfold_cuda/weights --out=/tmp/af2-sm61.pdb 2>&1 | tail -40
#    关注：CUBLAS_STATUS_NOT_SUPPORTED / "wants N bytes of shared memory" / pLDDT 是否合理
```

---

## 6.5 审计交付时的实时状态（晚于 §1 的裁决）

§5.2 建议的 `__grid_constant__` / `__nanosleep` 修复，在我完成审计时**已由父 agent 落地**
（`git status` 显示 6 个文件被改，**非我所改**；我只写了本文件）。改动形态与建议一致：

- `af3/src/flash_tc5.cuh`、`af3/src/glu90.cuh`、`af3/src/pair_tc5.cuh`、`ef2/src/pair90.cuh`、`ef2/src/triin90.cuh`
  各加入同一段，并把签名里的 `__grid_constant__` 换成 `LF_GRID_CONSTANT`：
  ```c
  #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
  #define LF_GRID_CONSTANT
  #else
  #define LF_GRID_CONSTANT __grid_constant__
  #endif
  ```
  该写法**正确**处理了 host pass（`__CUDA_ARCH__` 未定义时走 `#else`，注解保留），与 §5.2 给出的
  `!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700` 等价。5 处重复定义为逐字相同，C/C++ 允许，不产生告警。
- `af3/src/multigpu.cuh:383` 的 `__nanosleep(64)` 已用 `#if __CUDA_ARCH__ < 700` 改为空自旋。

**验证进行中**（采集时刻 00:29）：父 agent 正在跑 `bash build.sh --archs="61"`，
`nvcc ... -gencode arch=compute_61,code=sm_61` 正在并行编译 `af3.cu` / `af2.cu` / `ef2.cu`，
`/tmp/localfold-cuda-build.log` 当时 **0 条 error**（修复前为 74 条）。
**尚未完成，不能据此宣称已通过**：是否真能编过、以及编过之后的运行时行为（尤其 §5.3-1 的 bf16 contraction）
仍需单独验证。

> 提醒：去掉 `__grid_constant__` 带来的"参数按值拷贝"语义变化，对这些 kernel 在 sm_61 上**无影响**
> （函数体已在 `LF_*` 内编译掉、永不启动）；但若将来有人在 ≥70 的卡上改动这些 `LF_*` 守卫，
> 需注意该宏在 host pass 仍展开为 `__grid_constant__`。

---

## 7. 本次审计的覆盖范围与限制

- **已实测**：`nvcc -arch=sm_61` 可用；P4000 可执行 sm_61 内核；cuBLAS 12.8 SGEMM 正确；设备全部关键属性；
  `mfold.cu` / `af2 f8pair.cu` / `af3 f8pair.cu` / `ef2 fp8tri.cu` 四个 TU 编 sm_61 成功；
  父 agent 全量构建在 sm_61 上的真实失败（74 errors / 3 端口）。
- **未实测**：`msap` / `bioemu2` / `rfd4p` 的单独编译（按 include 传递闭包判定为阻塞，未逐端口跑 nvcc）；
  `cf-mfold` 的链接与运行；任何端口的**数值正确性**；`__grid_constant__` unblock 后能否真正跑通；
  显存峰值（8 GB 预算为基于 README 与设备能力的推断，非实测）。
- **未改动**：`repo/` 下零改动。所有分析均只读取证；`/tmp/w`、`/tmp/ga` 为审计临时产物，可删。
- 共享内存/带宽/编译时长的性能结论均为**基于代码与规格的推断**，未在本机测量；
  按规则不将未测收益写成已实现。

---

## 8. 参考的仓库内文档

- `README.md:48`（compute capability 7.5 声明，本次判定为文档层而非代码层约束）、`:52`（g++/curl/gzip/libzstd）、`:55-58`（磁盘）、`:124`（权重目录）
- `CLAUDE.md:26`（`--weights-dir`）、`:34`（rfd4p int8 bundle）
- `mfold/README.md:10`（1.47B Qwen3）、`:17`（torch 导出）、`:66`（`--weights`）、`:141`（5.9 GB 流式读）、`:160`（权重体积）
- `ef2/README.md:116,151`、`af2/README.md:87,137`、`rfd4p/README.md:28,171,174`
- `cpp/featurise/fetch.h:110-115`（默认权重目录）
