# Runbook: LocalFold CUDA on the Quadro P4000 (sm_61)

Scope: build `cf-af2` / `cf-ef2` / `cf-af3` from `repo/` for compute capability 6.1, run a minimal real
fold, and read the result honestly. Written 2026-12-12 against `repo` @ `c55cb2a`, `repo/cpp` @ `e846f87` (patches re-aligned 2026-12-13 to `a567807` / `8ee1833`),
branch `pascal-sm61`.

Nothing here edits `repo/`. Sources are owned by whoever owns the patch branch.

---

## 0. Verified state on this host (2026-12-12) — read this before trusting anything below

What was actually executed, and what came out:

| check | command | result |
|---|---|---|
| build wrapper | `scripts/build.sh --ports="af2,ef2 af3" --archs=61 --dry-run` | parses, resolves CUDA 12.8 itself, per-port plan printed |
| concurrency guard | `scripts/build.sh --ports="ef2" --archs=61 --detached` while another build ran | refused (exit 2), naming the live pid — it did **not** clobber the shared `/tmp` log |
| detached launch | `scripts/build.sh --ports="af2" --archs=61 --detached` | unit `cfbuild-af2-61-…` created in `user@<host>/app.slice/…service`, transcript written |
| the af2 binary | `repo/cf-af2 --help` | exit 0; `.arch` stamp `sm_61 … 5ea331ae20b617ab`; 19,007,384 bytes |
| all three ports | built by the main agent's own runs, then listed here | `cf-af2` 19,007,384 B, `cf-af3` 21,969,336 B, `cf-ef2` 18,480,744 B, each with a `sm_61` `.arch` stamp; `af3`'s compiler log ends `built af3 for sm_61` |
| per-port loop | `scripts/build.sh --ports="featurise" --archs=61` | exit 0, correct verdict on `cpp/featurise/featurise` (5,463,440 B); the empty compiler log is labelled "upstream rebuilt nothing", not presented as lost evidence; the run before it parked the af3 build's log as `.prev.log` |
| smoke timeout path | `scripts/smoke.sh --timeout=60` | exit **124**, `logs/smoke.tsv` row `… 124 60 0 (blank) cc=sm_61 …; TIMEOUT after 60s` |
| smoke no-download guard | `scripts/smoke.sh --no-download` | refused (exit 2) with the size of each port's first download; created no directory |

**Real folds HAVE been completed on this host** (af2 84.59, af3/boltz2 96.53, ef2/300m 88.02 CA-pLDDT on 6MRR chain A) once weights were reachable through `LF_HF_MIRROR=https://hf-mirror.com/`; without it, no fold — see §1,
network. Everything downstream of "weights present" is therefore unverified here: the fold itself, the
pLDDT numbers, the shared-memory ceiling in practice, and every `ef2`/`af3` flag combination (their
`--model=` values are taken from the binaries' own `--help`, which is not the same as having run them).

---

## 1. Network: huggingface.co is unreachable from this host

Measured: `github.com` 200, `pypi.org` 200, **`huggingface.co` and `cdn-lfs.huggingface.co` time out**
(`curl -4`, 8 s, no proxy in the environment, DNS fine). Every weight URL in `repo/cpp/featurise/fetch.h`
is under `huggingface.co/sokrypton/localfold/…`. Consequences:

- Any fold on this host hangs in the download stage **before** it ever touches the GPU, and a hang produces
  no output of its own — `--timeout` is what turns it into a recorded exit 124 instead of a mystery.
- Fix by supplying the weights, not by retrying: copy the whole directory (e.g. `model/`,
  `model-multimer/`, `model-mono-N-delta/` as applicable) into
  `/mnt/data_0/software/colabfold_cuda/weights/` from a machine that has them, then run with
  `--weights-dir` pointing there (that is `scripts/smoke.sh`'s default). A bundle counts as present only
  when its `manifest.json` is.
- `scripts/smoke.sh --no-download` is the cheap way to ask "would this run need the network?".

---

## 1. Environment prerequisites (verified on this host)

| item | value | why it matters |
|---|---|---|
| GPU | Quadro P4000, compute capability **6.1**, 14 SM, 8 GB | Pascal: no tensor cores, no FP8, `smemPerBlockOptin` **48 KB** (an A100: 227 KB) |
| driver | 575.57.08 | CUDA 12.8 runtime works |
| CUDA toolkit | `/usr/local/cuda-12.8` — **not on the default PATH** | every shell needs `export PATH=/usr/local/cuda-12.8/bin:$PATH`; `scripts/build.sh` does it itself |
| compiler | `g++` 14 (C++17) | featurisers are host C++; 14 emits `-Wstringop-overflow` **warnings** that are harmless |
| CPU / RAM | 40 cores / 30 GB | one port at a time is the sane default here |
| disk | `/` **28 GB free** (88 % used), `/mnt/data_0` 421 GB free | weights and outputs must not land under `$HOME` |
| weights | `/mnt/data_0/software/colabfold_cuda/weights` | **always pass `--weights-dir`**; the binaries default to `~/.cache/localfold`, which is on `/` |
| `repo/cpp` | submodule `sokrypton/colabfold-cpp`, populated | an empty `cpp/` fails the build immediately |

First-run weight downloads (nothing else is fetched): af2 `model_1_ptm` **74 MB**, ef2
`ef2-fast-300m` **~259 MB**, af3 `boltz2` **~1.1 GB**. A fold never downloads more than one model.

### Patches assumed to be in place (owned by the patch branch, not by these scripts)

- `LF_GRID_CONSTANT` replaces `__grid_constant__` in `af3/src/flash_tc5.cuh`, `af3/src/pair_tc5.cuh`,
  `af3/src/glu90.cuh`, `ef2/src/triin90.cuh`, `ef2/src/pair90.cuh` (`__grid_constant__` is CUDA 11.7+ and
  sm_70+ only).
- `__nanosleep` fallback in `af3/src/multigpu.cuh`.

All tensor-core paths (tcgen05 / wgmma / `mma.sync.m16n8k32` / TMA) are behind `sm_90a`/`sm_100a` macros
and are compiled out for `sm_61`; af2's flash attention has a complete non-tensor-core path
(`mma1688Emu`, `af2/src/flash.cuh:27-46`). cuBLAS 12.8 still ships sm_61 kernels.

---

## 2. Build

```bash
cd /mnt/data_0/software/colabfold_cuda
scripts/build.sh --help
scripts/build.sh --ports="af2" --archs=61 --dry-run          # what would run
scripts/build.sh --ports="af2 ef2 af3" --archs=61            # foreground, one port at a time
```

One upstream call per port (`bash repo/build.sh <port> --archs=61`), sequentially, so **each port is an
independent retry step** and its compiler log is preserved:

```
logs/build-<port>-<archs>-<ts>.log          the port's own upstream compiler log (the evidence)
logs/build-<port>-<archs>-<ts>.prev.log     whatever /tmp held before this port started
logs/build-<port>-<archs>-<ts>.stdout.log   the wrapper's capture of upstream stdout/stderr
```

Per-port verdict printed at the end of each port, and again in the summary:
port, exit code, `grep -c "error:"`, the first 3 `error:` lines verbatim, and whether `repo/cf-<port>`
exists (with size and `.arch` stamp).

Notes that save time:

- `repo/build.sh` **truncates** `/tmp/localfold-cuda-build.log` at start and compiles the named ports **in
  parallel**. That is exactly why this wrapper calls it once per port and archives the log: otherwise a
  failing port's log is gone as soon as another port starts, and one kill loses every port at once.
- `--resume` (default **on**) skips a port whose `repo/cf-<port>` is newer than every source it is built
  from. Upstream *also* skips on its own `.arch` source-hash stamp, which is the authoritative check.
- A `repo/cf-<port>` that exists is a *complete* binary: upstream compiles to a temporary name and moves it
  into place only when whole.

### Long builds: surviving the caller's cgroup (this host)

A bash tool call that returns can have its whole cgroup killed; `nohup`, `setsid`, `disown` do **not**
survive that, because the kill targets the cgroup, not the session. This host has `tmux` and
`systemd-run`, and a running systemd **user** manager, so a transient user unit puts the build in
`user@<host>/app.slice/<unit>.service` — outside the caller's `session-<n>.scope`:

```bash
scripts/build.sh --ports="af2 ef2 af3" --archs=61 --detached   # exit 0 = LAUNCHED, not built
scripts/build.sh --status                                      # unit state + per-port verdicts
systemctl --user stop cfbuild-...                              # stop it
```

Same mechanism, by hand, for anything else long:

```bash
systemd-run --user --unit=mytask --collect \
  --setenv=HOME="$HOME" --setenv=PATH=/usr/local/cuda-12.8/bin:$PATH \
  bash -c 'cd /mnt/data_0/software/colabfold_cuda && bash scripts/smoke.sh > logs/by-workflow-smoke.log 2>&1'
systemctl --user is-active mytask
```

---

## 3. Smoke: one real fold

```bash
scripts/smoke.sh --dry-run                 # resolved command, weights policy, nothing folded
scripts/smoke.sh                           # cf-af2, fixtures/6mrr-crystal.pdb chain A, 68 aa
scripts/smoke.sh --no-download             # fail fast instead of downloading
scripts/smoke.sh --port=ef2 --binary=repo/cf-ef2
```

Default input: **`repo/fixtures/6mrr-crystal.pdb`, chain A, 68 residues** — the smallest single-chain
fixture and the same target the af2 gate uses, so a smoke and a gate case are comparable. No ligand, no
template, no `--search` (nothing leaves the machine). The sequence is *read from the fixture*, not
hardcoded. Other chains, for scale: `1qys` A 91 aa, `1brs` A 108 aa, `1tim` A 247 aa, `5caj` A 255 aa.

Recorded per run in `logs/smoke.tsv` (8 columns, append-only):

```
ts  binary  input  exit  secs  out_bytes  plddt_mean  note
```

`plddt_mean` is the mean B-factor over the output PDB's CA atoms (pLDDT lives in the B-factor column).
`note` carries `cc=sm_<n> out=<dir>` plus any of: a `CUBLAS_STATUS_*`, a `cudaError*`, a
`wants N bytes of shared memory`, the `Error:` refusal line, or `TIMEOUT after Ns`. The full stdout/stderr
and a detail block are in `logs/smoke-<port>-<ts>/report.txt`.

Timeout: 900 s by default (`timeout --signal=TERM`), exit 124 means it hit it.

---

## 4. Reading the gate on a non-A100 card

```bash
python3 repo/af2/gate.py --only=6mrr --tmp=/tmp/cf-gate-af2      # or scripts/gate.sh
```

`scripts/gate.sh` is a pre-existing wrapper (not part of the build/smoke pair; its `bash -n` and `--help`
were checked, and its one recorded run at 00:30 died only because `repo/cf-af2` did not exist yet). Like a
fold, the gate needs weights, so on this host it is blocked by §1 too.

`repo/af2/gate-baseline.json` was recorded on an **A100**. A fold does not reproduce to the digit on another
GPU: different SM count, different reduction order, f16/bf16 paths that Pascal takes differently. So:

- **Bit-identical agreement is not a valid expectation.** Do not treat it as the acceptance test.
- Tolerances the gate itself applies: CA RMSD ≤ `max(0.05 Å, 1 % of baseline)`, pLDDT ≤ `0.5`
  (bonds 0.01 Å). Those were chosen for same-architecture noise, not for A100-vs-Pascal.
- **`FAILED` is the meaningful verdict on this card**: no structure written, a refusal, or an unscorable
  output. That is a real failure everywhere.
- **`MOVED` is expected and is a question, not a verdict**: "this card folds slightly elsewhere". With no
  `gate-baseline.<gpu>.json` for `quadro-p4000`, the gate falls back to the A100's numbers and will report
  MOVED for cases that are perfectly healthy here.
- What still has value on a P4000, in order: (1) the fold **runs at all** and writes a structure with CA
  atoms — that is what `scripts/smoke.sh` checks; (2) pLDDT is in a plausible range for the target
  (6MRR monomer: tens, not single digits); (3) a **self-consistent** baseline: once a smoke passes, record
  this card's own numbers with `--write`, commit only if the numbers look like a fold, and from then on
  compare Pascal-to-Pascal, where the tight tolerances mean something again; (4) the `oracles` arm, if the
  `af2/data-*/` directories exist here (they are gitignored and built by hand — check before trusting a
  "0 oracles" result; absent is not passing).

A gate run that dies with `FileNotFoundError: .../cf-af2` simply means the port is not built yet. Build
first, then gate.

---

## 5. Failure triage, in this order

**1. The compile was killed by the caller's cgroup.**
Symptoms: exit 137/143, no `built <port> for sm_61` line at the end of the archived log, the log ends
mid-`nvcc` without an `error:`, no `cf-<port>`. (An interrupted build is *not* a compile error — a kill
often yields `grep -c "error:" == 0`.)
Check: `tail` the archived log for `built <port>`; `cat /tmp/localfold-cuda-build` and `kill -0` the pid.
Fix: run it detached (`--detached` or `systemd-run --user`, §2), or build one port per call and re-run
`--resume` until all ports are present. Never diagnose a kill as a source problem.

**2. Shared memory: 48 KB is the Pascal ceiling.**
Symptoms: `wants N bytes of shared memory`, `cudaErrorInvalidValue` / `invalid argument` at kernel launch,
or a launch that silently refuses a block the A100 would accept. `sm_61` `smemPerBlockOptin` is **48 KB**
(227 KB on A100), and an opt-in above the per-block limit fails at launch, not at compile time. Anything
sized for Hopper/Blackwell shapes (large tile flash attention, big triangle-contraction tiles) can hit this
even after it compiles.
Check: `scripts/smoke.sh` records the exact `wants N bytes of shared memory` string in the `note` column of
`logs/smoke.tsv`. Compare N against 48 KB (`49152`).
Fix belongs in the kernel's tile selection (source work), not in these scripts. Report file:line to the
patch owner.

**3. nvcc / toolkit not found.**
`no nvcc: looked at CUDA_HOME, /usr/local/cuda-12.8, /usr/local/cuda`. Export the PATH or pass
`--cuda=<dir>`. `nvcc warning : Support for offline compilation ... prior to <compute/sm/lto>_75` is
expected for `--archs=61` and harmless.

**4. Empty `cpp/`.** `git -C repo submodule update --init` — the featurisers are the submodule.

**5. Weights: offline, or the wrong directory.**
On this host specifically: `huggingface.co` does not answer (§1), so a fold stalls in the download with no
output at all — check with `curl -4 -sS -o /dev/null -w '%{http_code}' https://huggingface.co` (it hangs)
before blaming the binary. `--no-download` turns "would download" into a clean refusal. A fold that fills
`/` is a missing `--weights-dir` (§1).

**6. At run time: cuBLAS not found.** `libcublas.so.12: cannot open shared object file` → the binary was
linked without an rpath; rebuild with `--rpath=`, or put the toolkit's `lib64` on `LD_LIBRARY_PATH`
(`scripts/build.sh` exports it).

**7. A refusal, not a crash.** af2 takes protein chains only: a ligand, nucleic acid, modified residue or
covalent bond is refused in one `Error:` line with a nonzero exit — that is correct behaviour, not a bug.

---

## 6. What these scripts do and do not establish

They establish: the port builds from these sources for sm_61, the log of that build survives, the binary
runs a real fold, a structure with CA atoms is written, and its pLDDT mean plus any CUDA/cuBLAS/shared-memory
complaint is on record in `logs/smoke.tsv`.

They do not establish: numerical equivalence to an A100 (impossible, and not the goal), correctness of the
port's kernels beyond "a structure came out", or that every port works — each port needs its own build and
its own smoke row. A green smoke is a floor, not a verdict.


## 8 (main agent, 2026-12-12) corrections to this runbook

- **`--gres=gpu:1` is required in every sbatch header.** Without it this single-GPU node runs two jobs concurrently:
  an af2 gate and an ef2 default-model fold overlapped and the second one died on `CUDA out of memory`
  (`af3/src/common.cuh:2652`). Every script in `slurm/` now sets it.
- **Cross-card comparison uses the port's SELF-REPORTED pLDDT** (what `gate.py` parses from stdout), never the
  CA B-factor mean: on ef2 those are 83.12 (all-atom) and 88.02 (CA) for the same fold.
- **The A100 baseline in `gate-baseline.json` is the right comparator on this card**, with the gate's own tolerances
  (pLDDT ±0.5, RMSD ±0.05 Å or 1%). "Another card, so not comparable" is wrong: af2 (84.59 vs 84.64) and
  af3/boltz2 (96.71 vs 96.49) both hit it.
- **ef2's default model is `ef2-fast-600m`**; `scripts/smoke.sh` passes `--model=ef2-fast-300m`, so an ef2 smoke row
  is NOT comparable to the ef2 gate baseline (which is at the default model).
