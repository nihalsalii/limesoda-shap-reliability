"""Run the revision analyses (steps 7 and 8) in parallel.

Plan (repetitions / seeds):
  raw : step 7 with 10 repetitions; step 8 with 5 repetitions and 5 seeds
  snv : step 7 with 1 repetition;  step 8 with 2 repetitions
  sg1 : step 7 with 1 repetition;  step 8 with 2 repetitions
Repetitions are added, not recomputed, when a larger number is set later.

  ossl: step 9, independent validation on the Open Soil Spectral Library

Usage:
  python run_revision.py                  # raw, snv and sg1
  python run_revision.py raw              # only the raw spectra
  python run_revision.py raw --workers 4  # choose the number of parallel processes
  python run_revision.py raw --step 8     # only step 8 (e.g. on a second computer)
  python run_revision.py ossl --ossl-dir "C:\\path\\to\\data\\processed"

Every job resumes from its results files, so the script can simply be restarted
after an interruption (e.g. a restart of the computer). Logs: results/logs/.
"""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

os.chdir(os.path.dirname(os.path.abspath(__file__)))

PLAN = {  # prep: (step 7 repetitions, step 8 repetitions, step 8 seeds)
    "raw": (10, 5, 5),
    "snv": (1, 2, 1),
    "sg1": (1, 2, 1),
}

args = sys.argv[1:]
workers = max(2, min(6, (os.cpu_count() or 2) // 2))
if "--workers" in args:
    i = args.index("--workers")
    workers = int(args[i + 1])
    del args[i:i + 2]
steps = {"7", "8"}
if "--step" in args:
    i = args.index("--step")
    steps = {args[i + 1]}
    del args[i:i + 2]
ossl_dir = None
if "--ossl-dir" in args:
    i = args.index("--ossl-dir")
    ossl_dir = args[i + 1]
    del args[i:i + 2]
preps = args or list(PLAN)
if "ossl" in preps and not ossl_dir:
    sys.exit("Give the folder of the processed OSSL files with --ossl-dir.")
os.makedirs("results/logs", exist_ok=True)
py = sys.executable

jobs = []
for prep in preps:
    if prep == "ossl":
        for s in range(workers):
            jobs.append((f"step9_ossl_{s}", [py, "-u", "09_ossl_validation.py", ossl_dir,
                                             str(s), str(workers)]))
        continue
    reps7, reps8, seeds8 = PLAN[prep]
    for s in range(workers if "7" in steps else 0):
        jobs.append((f"step7_{prep}_{s}", [py, "-u", "07_repeated_stability.py", prep, str(reps7),
                                           str(s), str(workers)]))
    for s in range(workers if "8" in steps else 0):
        jobs.append((f"step8_{prep}_{s}", [py, "-u", "08_repeated_agreement.py", prep, str(reps8),
                                           str(seeds8), str(s), str(workers)]))

t0 = time.time()


def run(job):
    label, cmd = job
    with open(f"results/logs/{label}.log", "a", encoding="utf-8") as log:
        code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
    print(f"[{(time.time() - t0) / 60:.0f} min] {label} {'finished' if code == 0 else 'FAILED'}",
          flush=True)
    return code


print(f"Pre-treatments: {', '.join(preps)} | {len(jobs)} jobs on {workers} parallel processes",
      flush=True)
with ThreadPoolExecutor(max_workers=workers) as pool:
    codes = list(pool.map(run, jobs))
if any(codes):
    sys.exit("Some jobs failed; see results/logs/. Restart the script to resume.")
print(f"All revision analyses finished in {(time.time() - t0) / 3600:.1f} h.")
