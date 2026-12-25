#!/usr/bin/env python3
"""P4000 rerun of bench/references/scripts/ours_today.py (the REPRODUCE.md protocol).

Same protocol as the A100 numbers in bench/references/RESULTS.md ("ours (cf-af3 main) | A100 | warm / e2e"):
  - b512 single sequence (cases.json / seq.txt), no templates
  - 4 trunk passes (--recycles=3), 200 diffusion steps, 1 sample
  - warm: the SECOND fold of a two-line --batch in one process ("total N ms")
  - end to end: a fresh process, launch to saved file, run twice, the second is the number

Usage: bench_repro_p4000.py <model> [<model> ...]
Writes logs/bench-repro-p4000/<model>.json and a tsv row per model.
"""
import json, os, re, subprocess, sys, time, threading

ROOT = "/mnt/data_0/software/colabfold_cuda"
BIN = os.path.join(ROOT, "repo", "cf-af3")
WEIGHTS = os.path.join(ROOT, "weights")
OUT = os.path.join(ROOT, "logs", "bench-repro-p4000")

os.makedirs(OUT, exist_ok=True)
seq = json.load(open(os.path.join(ROOT, "repo/bench/references/scripts/cases.json")))["b512"][0]
assert len(seq) == 512
F0 = ["--steps=200", "--samples=1", "--accept-model-terms=alphafold3"]
F = ["--recycles=3"]


class PeakSampler:
    """nvidia-smi memory.used every 0.3 s in a thread, as scripts/bench_run.py does."""
    def __init__(self, interval=0.3):
        self.interval = interval
        self.peak = 0
        self.baseline = 0
        self._stop = threading.Event()
        self._t = None

    def _sample(self):
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10)
            v = int(r.stdout.strip().splitlines()[0].strip())
            if v > self.peak:
                self.peak = v
        except Exception:
            pass

    def _run(self):
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval)

    def __enter__(self):
        self._sample()
        self.baseline = self.peak
        self._stop.clear()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        if self._t:
            self._t.join(timeout=2)


def run(cmd):
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p, time.time() - t0


def main(models):
    results = []
    for m in models:
        rec = {"model": m, "seq": "b512", "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}

        # ---- warm: two-line --batch in one process, take the 2nd "total N ms"
        batch = os.path.join(OUT, f"{m}.batch")
        with open(batch, "w") as f:
            for i in range(2):
                f.write(f"{OUT}/{m}_batch{i}.pdb --sequence={seq}\n")
        with PeakSampler() as pk:
            p, wall = run([BIN, f"--model={m}", f"--batch={batch}", "--weights-dir=" + WEIGHTS, *F0, *F])
        totals = re.findall(r"total ([\d.]+) ms", p.stdout + p.stderr)
        rec["warm_ms"] = float(totals[1]) if len(totals) > 1 else None
        rec["warm_totals_all"] = totals
        rec["warm_rc"] = p.returncode
        rec["warm_wall_s"] = round(wall, 1)
        rec["warm_peak_mib"] = pk.peak
        rec["warm_base_mib"] = pk.baseline
        rec["warm_tail"] = (p.stdout + p.stderr).strip().splitlines()[-3:]
        print("warm", m, rec["warm_ms"], "rc", rec["warm_rc"], flush=True)

        # ---- end to end: fresh process, run twice, the second is the number
        e2e = []
        peaks = []
        for k in range(2):
            with PeakSampler() as pk:
                q, wall = run([BIN, f"--model={m}", f"--sequence={seq}", f"--out={OUT}/{m}_e2e{k}.pdb",
                               "--weights-dir=" + WEIGHTS, *F0, *F])
            e2e.append(round(wall, 2) if q.returncode == 0 else None)
            peaks.append(pk.peak)
            rec[f"e2e{k}_tail"] = (q.stdout + q.stderr).strip().splitlines()[-2:]
        rec["e2e_s"] = e2e
        rec["e2e_peak_mib"] = peaks
        print("e2e", m, e2e, flush=True)

        json.dump(rec, open(os.path.join(OUT, f"{m}.json"), "w"), indent=1)
        results.append(rec)
    return results


if __name__ == "__main__":
    models = sys.argv[1:] or ["boltz2", "af3"]
    r = main(models)
    print(json.dumps(r, indent=1))
