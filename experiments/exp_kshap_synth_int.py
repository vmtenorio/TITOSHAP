"""
exp_kshap_synth_int.py -- our harness (stage_recovery of exp_kshap_shared_causal.py, imported unchanged) on the
rebuilt SYNTH-INT dataset (colleague's generator, data_prep/build_synth_int.py -> data/DATA_SYNTH_INT).
Env: KSH_N (50), KSH_S (3), KSH_MULTS ("1,2,10,40" -> budgets 201,402,2010,8040), KSH_THREADS (<=8).
Output: outputs/kshap_shared_causal/synth_int/results.{pkl,json}; tables by analysis/report_kshap_synth_int.py.
"""
import os, sys
import exp_kshap_shared_causal as E   # sets CPU-only/thread env; cwd-independent via its own sys.path inserts

if __name__ == "__main__":
    N = int(os.environ.get("KSH_N", 50)); S = int(os.environ.get("KSH_S", 3))
    mults = tuple(int(m) for m in os.environ.get("KSH_MULTS", "1,2,10,40").split(","))
    E.stage_recovery(E.BASE + "/data/DATA_SYNTH_INT", "synth_int", "model_synth_gru.keras", N, S, mults,
                     {"generator": "data_prep/build_synth_int.py (colleague's SYNTH-INT, seed 42, retrained)",
                      "gt_mask_agg": "max over t_out of gt_mask_per_tout (add_gt_agg.py)"})
