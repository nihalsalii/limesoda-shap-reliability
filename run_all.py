"""Run the complete analysis (steps 1-6).

Steps 1 and 2 are long (several hours on a desktop computer) and are run in
parallel. Both resume from their results files if interrupted, so the script
can simply be restarted. Delete the files in results/ to recompute from scratch.
"""
import os
import subprocess
import sys
import time

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)
py = sys.executable
n_workers = max(2, min(6, (os.cpu_count() or 2) // 2))
print(f"Using {n_workers} parallel workers.", flush=True)


def count(path):
    return sum(1 for _ in open(path, encoding="utf-8")) if os.path.exists(path) else 0


t0 = time.time()
procs = [subprocess.Popen([py, "-u", "01_stability_and_accuracy.py"],
                          stdout=open("results/step1.log", "a"), stderr=subprocess.STDOUT)]
n2 = n_workers - 1
for s in range(n2):
    procs.append(subprocess.Popen([py, "-u", "02_cross_model_agreement.py",
                                   "results/crossmodel_results.jsonl", str(s), str(n2)],
                                  stdout=open(f"results/step2_{s}.log", "a"), stderr=subprocess.STDOUT))
while any(p.poll() is None for p in procs):
    time.sleep(60)
    print(f"[{(time.time() - t0) / 60:.0f} min] step 1: {count('results/stability_results.jsonl')}/42, "
          f"step 2: {count('results/crossmodel_results.jsonl')}/42", flush=True)
if any(p.returncode for p in procs):
    sys.exit("A step failed; see the log files in results/.")
subprocess.run([py, "03_kernel_shap_check.py"], check=True)
subprocess.run([py, "04_statistics.py"], check=True)
subprocess.run([py, "05_figures.py"], check=True)
subprocess.run([py, "06_mlp_exclusion_check.py"], check=True)
print("Done.")
