"""Run step 11 (TabPFN comparison): accuracy on all tasks, then the SHAP comparison.

Usage: python run_tabpfn.py [--workers 3] [--threads 2]
Each worker is one process using `threads` CPU threads (workers x threads should not
exceed the number of logical processors). Resumes from its results files.
"""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

os.chdir(os.path.dirname(os.path.abspath(__file__)))
args = sys.argv[1:]
workers = int(args[args.index("--workers") + 1]) if "--workers" in args else 3
threads = args[args.index("--threads") + 1] if "--threads" in args else "2"
os.makedirs("results/logs", exist_ok=True)
env = {**os.environ, "TABPFN_THREADS": threads}
t0 = time.time()


def run(job):
    mode, s = job
    with open(f"results/logs/step11_{mode}_{s}.log", "a", encoding="utf-8") as log:
        code = subprocess.call([sys.executable, "-u", "11_tabpfn_comparison.py", mode, str(s), str(workers)],
                               stdout=log, stderr=subprocess.STDOUT, env=env)
    print(f"[{(time.time() - t0) / 60:.0f} min] step11_{mode}_{s} {'finished' if code == 0 else 'FAILED'}",
          flush=True)
    return code


print(f"TabPFN comparison | {workers} processes x {threads} threads", flush=True)
for mode in ["accuracy", "shap"]:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        codes = list(pool.map(run, [(mode, s) for s in range(workers)]))
    if any(codes):
        sys.exit("Some jobs failed; see results/logs/. Restart to resume.")
print(f"Finished in {(time.time() - t0) / 3600:.1f} h.")
