"""
Gradient-based attribution baselines for TF Keras multi-output models.
Both return (T_i, F) attribution arrays (absolute values).
"""
import numpy as np
import tensorflow as tf


def integrated_gradients(sample_np, model, steps=50, baseline=None):
    """Integrated Gradients (Sundararajan 2017).

    Parameters
    ----------
    sample_np : np.ndarray, shape (T, F)
    model     : tf.keras.Model  (output shape (1, T_o, 1) or (1, T_o))
    steps     : int             number of interpolation steps
    baseline  : np.ndarray or None  shape (T, F); defaults to zeros

    Returns
    -------
    np.ndarray shape (T, F) — abs(IG)
    Target scalar: mean of all output timesteps.
    """
    T, F = sample_np.shape
    if baseline is None:
        baseline = np.zeros((T, F), dtype=np.float32)
    baseline_tf = tf.constant(baseline[np.newaxis], dtype=tf.float32)
    sample_tf   = tf.constant(sample_np[np.newaxis], dtype=tf.float32)

    # Use a single persistent tf.Variable (avoids graph retracing per step)
    interp_var = tf.Variable(tf.zeros_like(baseline_tf), trainable=True, dtype=tf.float32)
    delta = sample_tf - baseline_tf

    grads = []
    for alpha in np.linspace(0.0, 1.0, steps):
        interp_var.assign(baseline_tf + float(alpha) * delta)
        with tf.GradientTape() as tape:
            out = model(interp_var, training=False)
            scalar = tf.reduce_mean(out)
        g = tape.gradient(scalar, interp_var)
        grads.append(g[0].numpy())  # (T, F)

    avg_grads = np.mean(grads, axis=0)           # (T, F)
    ig = (sample_np - baseline) * avg_grads      # (T, F)
    return np.abs(ig)


def gradient_x_input(sample_np, model):
    """Gradient x Input. Single forward+backward pass.

    Parameters
    ----------
    sample_np : np.ndarray, shape (T, F)
    model     : tf.keras.Model

    Returns
    -------
    np.ndarray shape (T, F) — abs(grad * input)
    Target scalar: mean of all output timesteps.
    """
    sample_tf = tf.Variable(sample_np[np.newaxis], dtype=tf.float32)
    with tf.GradientTape() as tape:
        out = model(sample_tf, training=False)
        scalar = tf.reduce_mean(out)
    g = tape.gradient(scalar, sample_tf)[0].numpy()  # (T, F)
    return np.abs(sample_np * g)


# ---------------------------------------------------------------------------
# PER-OUTPUT-STEP variants (added 2026-09-15)
# ---------------------------------------------------------------------------
# The two functions above collapse the model's T_o outputs with tf.reduce_mean BEFORE
# differentiating, so they return a single (T,F) map that must then be broadcast across
# every output step. That collapse is an adaptation WE invented: Integrated Gradients
# (Sundararajan et al. 2017) and Gradient x Input are defined for a scalar target and are
# applied per output component in the original papers (e.g. per class). Attributing to
# p[t_o] for each t_o is therefore the literal, unmodified definition -- not a favour we
# do the baseline.
#
# COST NOTE (this is the real asymmetry vs perturbation methods): a masked FORWARD pass
# returns the whole T_o-vector at once, so Occlusion / KernelSHAP / WinTSR get the
# output axis for free. A BACKWARD pass does not -- each output component needs its own
# gradient. So the per-output-step variants below cost T_o x (steps) and T_o backward
# passes respectively.

# SPEED-UP 2026-09-30. The original per-output IntGrad ran steps*T_o separate EAGER backward
# passes per instance (6,400 on HAPT, ~59 min/instance) on ~1 core. It is now ONE compiled
# tf.function that takes all interpolation points as a batch and returns the per-sample
# jacobian (B, T_o, T, F) via tape.batch_jacobian. pfor stays DISABLED (the jacobian loops
# over T_o inside the compiled graph), so the gradient path is the same one qualified on
# 2026-09-15. Validated against the eager version on CPU (max rel. err 1e-7 on synth and
# HAPT) and on the BPTT non-zero count (2100/2100 synth, 49536/49536 HAPT); ~1000x faster.
# The eager version is kept in baselines_gradient.py.bak_20260930_slow_ig.
_JAC_CACHE = {}


def _batched_jacobian_fn(model):
    fn = _JAC_CACHE.get(id(model))
    if fn is None:
        @tf.function(reduce_retracing=True)
        def fn(xb):                                                 # (B, T, F)
            # persistent=True is REQUIRED by batch_jacobian when pfor is disabled.
            with tf.GradientTape(persistent=True) as tape:
                tape.watch(xb)
                out = tf.reshape(model(xb, training=False), [tf.shape(xb)[0], -1])
            return tape.batch_jacobian(out, xb, experimental_use_pfor=False)  # (B,T_o,T,F)
        _JAC_CACHE[id(model)] = fn
    return fn


def _per_output_jacobian_batch(model, xb_np):
    """d out[b, t_o] / d x[b] for a batch of inputs, as (B, T_o, T, F) float64."""
    jac = _batched_jacobian_fn(model)(tf.constant(xb_np, dtype=tf.float32))
    if jac is None:
        raise RuntimeError(
            "batch_jacobian returned None: the model is not differentiable w.r.t. its "
            "input in this environment, so the per-output gradient baselines cannot be "
            "computed. Refusing to return zeros silently."
        )
    return np.asarray(jac).astype(np.float64)


def integrated_gradients_per_output(sample_np, model, steps=50, baseline=None, chunk=64):
    """Integrated Gradients targeting EACH output timestep separately.

    Returns
    -------
    np.ndarray shape (T_o, T, F) — abs(IG) with a genuine per-output-step axis.
    Cost: T_o * steps backward passes, executed as ceil(steps/chunk) batched calls.
    Same Riemann rule as before: alphas = linspace(0, 1, steps), endpoints included.
    """
    T, F = sample_np.shape
    if baseline is None:
        baseline = np.zeros((T, F), dtype=np.float32)
    x = sample_np.astype(np.float32)
    b = baseline.astype(np.float32)
    alphas = np.linspace(0.0, 1.0, steps).astype(np.float32)

    acc = None
    for s in range(0, steps, chunk):
        a = alphas[s:s + chunk][:, None, None]
        j = _per_output_jacobian_batch(model, b[None] + a * (x - b)[None]).sum(axis=0)
        acc = j if acc is None else acc + j

    avg_grads = acc / steps                                        # (T_o, T, F)
    ig = (sample_np - baseline)[np.newaxis, :, :] * avg_grads
    return np.abs(ig)


def gradient_x_input_per_output(sample_np, model):
    """Gradient x Input targeting EACH output timestep separately.

    Returns (T_o, T, F) abs(grad * input). Cost: T_o backward passes.
    """
    jac = _per_output_jacobian_batch(model, sample_np[np.newaxis])[0]   # (T_o, T, F)
    return np.abs(sample_np[np.newaxis, :, :] * jac)
