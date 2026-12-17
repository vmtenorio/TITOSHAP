# TITO-SHAP

Code for *TITO-SHAP: Explainability for Recurrent Models with Irregular Multivariate Time-Series Inputs and Temporal Outputs*.

A TITO (temporal-input to temporal-output) model maps an input matrix `X` of `T_i` timesteps and `F` features to a vector of `T_o` outputs, one per output step.
This repository implements per-output-step attribution over the `(feature, input timestep)` cells, the TITO-SHAP family of feature-level methods, the baselines they are compared against, and the evaluation harness.

## Methods

The code uses short internal names for the paper's methods.

| Paper name | Code name | Description | Model evaluations |
|---|---|---|---|
| TITO-SHAP-KS | `App1` | feature-column coalitions, minimum-norm solve (= column Occlusion / `T_i`) | `F+1` |
| TITO-SHAP-CAU | `App2` | causal window per output step | `F+1` |
| TITO-SHAP-SMO | `App3` | temporal-smoothness regularizer, Sylvester solve | `F+1` |
| TITO-SHAP-LR | `App4` | rank-`R` Kronecker (low-rank) attribution | `F+1` |
| Occlusion | `Occlusion` | one cell masked at a time, change read at every output step | `T_i F+1` |
| Occlusion_last / Occlusion_mean | `Occlusion_last`, `Occlusion_mean` | output-collapsed controls (scalar-output explainers) | `T_i F+1` |
| WinTSR | `WinTSR` | windowed temporal saliency rescaling, per output step | `T_i+T_i F+1` |
| Integrated Gradients / Gradient x Input | `IntGrad`, `GradxInput` | one backward pass per output step | gradient |
| Shared causal KernelSHAP (SCK) | `titoshap/shared_kshap.py` | Shapley kernel, `K` sampled coalitions shared across output steps, causal sub-game per output step; exact efficiency | `K` |
| Random | `Random` | i.i.d. uniform per cell | none |

Masked cells are replaced by the per-feature training mean (inputs are standardized, so the baseline is close to zero).

## Layout

```
titoshap/      solvers (TITOSHAP.py), attribution wrappers and metrics (metrics_tito.py), gradient baselines
experiments/   experiment drivers (synthetic, real datasets, ablations, stability, controls, attribution maps)
analysis/      paired tests, equivalence tests (TOST), gating, column-wise control statistics
plots/         figures from saved outputs only
data_prep/     dataset builders and the AMR model trainer
tests/         solver tests
scripts/       run_benchmark.sh, the serial benchmark driver
```

Every experiment writes `results.json` and `results.pkl` with metadata (seed, dataset, hyperparameters, timestamp) under `outputs/<experiment>/`.
Plotting and analysis scripts read those files only.

## Installation

```bash
pip install -r requirements.txt
```

Experiments run on CPU only (`CUDA_VISIBLE_DEVICES=""` is set by the scripts): the GPU TensorFlow build returned wrong per-output gradients for the recurrent models in our tests.
The seed is 42.

## Data

Data and trained models are not included in this repository.
Put each dataset under `data/` (or point `TITOSHAP_ROOT` to another root that contains a `data/` folder):

| Folder | Source | How to build |
|---|---|---|
| `data/DATA_SYNTH` | generated in-repo | `python data_prep/build_synth.py` |
| `data/DATA_HAPT` | UCI HAPT dataset, raw inertial recordings in `extracted/RawData` | `python data_prep/build_hapt.py` |
| `data/DATA_SEPSIS` | PhysioNet/CinC Challenge 2019, training set A, in `raw/training_setA` | `python data_prep/build_sepsis.py` |
| `data/DATA_MIMIC_OS` | MIMIC-III (credentialed access); cohort cache in `data/MIMIC_COHORT` or `MIMIC_COHORT_DIR` | `python data_prep/build_mimic_organsupport.py` |
| `data/DATA_SYNTH_XOR`, `data/DATA_SYNTH_XOR_SMALL` | pure-interaction synthetic (output = sign of the product of two feature means) and a `d=14` reduced version, generated in-repo | `python data_prep/build_synth_xor.py [out_dir T F N_TR H1 H2]` (defaults build `DATA_SYNTH_XOR`; the small one uses `data/DATA_SYNTH_XOR_SMALL 7 2 20000 32 16`) |
| `data/DATA_SYNTH_INT` | synthetic with an additive window, a lagged multiplicative interaction and a correlated distractor, generated in-repo | `python data_prep/build_synth_int.py data/DATA_SYNTH_INT && python data_prep/add_gt_agg.py` |
| `data/DATA_AMR` | ICU antimicrobial-resistance data, not public | `data_prep/train_model.py` trains the GRU |

Each folder holds `X_{tr,va,te}_norm.npy` (`float32`, shape `(N, T, F)`, standardized with training statistics), `Y_{tr,va,te}_seq.npy` (`(N, T, 1)`, per-timestep binary label), `mu.npy`, `sd.npy`, `feature_names.npy`, a two-layer GRU `model_<name>_gru.keras` with `return_sequences=True`, and `build_meta.json`.
A dataset is a valid TITO benchmark only if its per-timestep label varies over time within instances; the builders store `label_varies_frac` and stop if it is below 0.20.
The synthetic builder also writes the ground-truth attribution masks.

## Reproducing the experiments

```bash
bash scripts/run_benchmark.sh          # all instances; pass a number to explain fewer, e.g. bash scripts/run_benchmark.sh 5
```

or step by step:

```bash
python tests/test_solvers.py && python tests/test_smo.py
python experiments/exp_synth_tito.py
DS=sepsis python experiments/exp_real_tito.py        # DS in hapt | sepsis | mimic_os | amr
python analysis/analyze_paired.py                    # tied-with-best sets
python analysis/analyze_tost.py                      # equivalence tests
DS=sepsis python experiments/exp_colwise_control.py  # whole-column control
python analysis/analyze_colwise_control.py
```

Shared causal KernelSHAP study (validation, recovery on the synthetic, SYNTH-XOR and SYNTH-INT datasets, exact-Shapley error):

```bash
for st in validate synth xor exact; do python experiments/exp_kshap_shared_causal.py $st; done
python experiments/exp_kshap_synth_int.py      # budgets 1x, 2x, 10x, 40x the evaluations of Occlusion
python analysis/report_kshap_shared.py && python analysis/report_kshap_synth_int.py
```

The estimation-error study (shared KernelSHAP, causal or not, against permutation sampling and per-output loops, with a high-budget permutation reference) is in `experiments/shapley_estimation/`; see its README.

Useful environment variables: `DS` (dataset), `N_EXPLAIN` (number of explained instances), `DELETION_OPS` (`mean,ffill,road`), `OUT_SUFFIX`, `NUM_THREADS`, and for the sampled-Shapley study `KSH_N`, `KSH_S` (sampling seeds), `KSH_MULTS` (budget multiples of Occlusion), `KSH_THREADS`.

## Metrics

Per-output-step deletion and insertion areas (AUDC, AUIC) under three deletion operators (`mean`, `ffill`, `road`), precision@K against the planted mask (synthetic), acausal leakage, the HRX margin, temporal coherence of contributions (tcc), stability under input noise, and cost in model evaluations and wall-clock time.
Rankings use an exact-tie lexicographic sort with no rounding of attribution values.

## Citation

Add the reference to the paper here once it is public.
