"""Adds gt_mask_agg.npy (max over output steps of gt_mask_per_tout) to DATA_SYNTH_INT; build_synth_int.py does not write it
but experiments/exp_kshap_shared_causal.py (stage_recovery) requires it."""
import os, numpy as np
ROOT = os.environ.get("TITOSHAP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "DATA_SYNTH_INT") + "/"
g = np.load(D + "gt_mask_per_tout.npy"); np.save(D + "gt_mask_agg.npy", g.max(0).astype(np.float32)); print(g.shape, g.max(0).sum())
