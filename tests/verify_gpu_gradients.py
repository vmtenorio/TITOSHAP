"""
verify_gpu_gradients.py — Is the GPU TensorFlow build safe for per-output gradients yet?

BACKGROUND. On 2026-09-15 the GPU build silently returned WRONG per-output gradients:
IntGrad and GradxInput came back bit-identical across all 50 synthetic instances
(max|diff| = 0.00000000) while differing visibly on CPU. Root cause was looping
tape.gradient over a persistent tape; the fix was a single
tape.jacobian(..., experimental_use_pfor=False) call. Everything was moved to CPU and the
GPU was never re-qualified. Idle GPUs are not a reason to trust them, so this re-qualifies
the fixed code before any long run is allowed to use one.

PASS criteria, on the same instances:
  1. IntGrad and GradxInput must NOT be identical to each other on GPU (the original
     symptom), and
  2. every method's GPU attribution must agree with its CPU attribution to within tol.

Writes outputs/device_check.json. A PASS does not switch anything on by itself — the suite
still runs CPU-only until a human flips it, because the failure mode was silent.
"""
import json
import os
import subprocess
import sys

BASE = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOL = 1e-3
N = 3

WORKER = r'''
import os, sys, json
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1]
sys.path.insert(0, os.path.join(BASE, "titoshap")); sys.path.insert(0, os.path.join(BASE, "experiments"))
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from tensorflow.keras.models import load_model
import metrics_tito as mt
D = os.path.join(BASE, "data", "DATA_SYNTH")
X = np.load(D + "/X_te_norm.npy").astype(np.float32)
model = load_model(D + "/model_synth_gru.keras", compile=False)
T, F = 20, 10
mu_f = X.mean(axis=(0, 1)).astype(np.float32)
out = {}
for m in ("IntGrad", "GradxInput", "Occlusion", "App2_cell"):
    acc = []
    for i in range(3):
        full, _ = mt.method_cell_attr(m, X[i], model, T, F, mu_f=mu_f,
                                      rng=np.random.RandomState(i))
        acc.append(np.asarray(full, dtype=np.float64))
    out[m] = np.stack(acc).tolist()
print("@@@" + json.dumps(out))
'''


def run(dev):
    p = subprocess.run([sys.executable, "-c", WORKER, dev], capture_output=True, text=True)
    for line in p.stdout.splitlines():
        if line.startswith("@@@"):
            return {k: __import__("numpy").asarray(v) for k, v in json.loads(line[3:]).items()}
    raise RuntimeError(f"worker failed on device {dev!r}:\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")


def main():
    import numpy as np
    report = {"tol": TOL, "n_instances": N}
    try:
        cpu = run("")
        gpu = run("0")
    except Exception as e:
        report.update(status="ERROR", detail=f"{type(e).__name__}: {e}", gpu_safe=False)
        _write(report); return

    # Symptom 1: the two gradient methods collapsing onto each other.
    d = float(np.max(np.abs(gpu["IntGrad"] - gpu["GradxInput"])))
    report["gpu_intgrad_vs_gradxinput_maxdiff"] = d
    report["distinct_on_gpu"] = bool(d > 0)

    # Symptom 2: GPU disagreeing with CPU.
    report["cpu_vs_gpu"] = {}
    ok = report["distinct_on_gpu"]
    for m in cpu:
        scale = float(np.abs(cpu[m]).max()) or 1.0
        rel = float(np.max(np.abs(cpu[m] - gpu[m]))) / scale
        report["cpu_vs_gpu"][m] = rel
        if rel > TOL:
            ok = False
    report["gpu_safe"] = bool(ok)
    report["status"] = "PASS" if ok else "FAIL"
    _write(report)


def _write(report):
    p = os.path.join(BASE, "outputs", "device_check.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))
    print(f"\nwrote {p}")
    print("NOTE: a PASS does not enable GPU anywhere. The suite stays CPU-only until a "
          "human flips it, because the original failure was silent.")


if __name__ == "__main__":
    main()
