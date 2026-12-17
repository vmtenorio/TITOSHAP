# Shapley-estimation study (shared KernelSHAP vs permutation sampling vs loops)

Scripts by C. Soguero-Ruiz's group's study, copied unchanged except for paths (`core.py` default data directory) and the aggregation tags.
`core.py` holds the estimators (`ks_shared` = non-causal shared KernelSHAP, `ks_shared_causal` = shared causal KernelSHAP, `ks_loop`, `perm_shared`, `occlusion`) and the metrics; `run_exp.py` runs all methods on one dataset; `aggregate.py` and `make_tables.py` produce the tables.

```bash
cd experiments/shapley_estimation
TF_NUM_INTRAOP_THREADS=1 I0=0 NI=50 python run_exp.py ../../data/DATA_SYNTH_INT/ INT
TF_NUM_INTRAOP_THREADS=1 I0=0 NI=50 python run_exp.py ../../data/DATA_SYNTH/ ORIG
python aggregate.py; python make_tables.py
```

Environment variables: `I0`, `NI` (instances), `REPS` (sampling seeds, default 2), `REFP` (reference permutations, default 300), `RIDGE` (default 1e-3 in `run_exp.py`).
