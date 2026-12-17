import torch
from scipy.linalg import solve_sylvester
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def _mask_vec(mask_value, F):
    """Normalise `mask_value` to a (F,) float32 torch tensor.

    HISTORY: every masking routine below used to hard-code `parameter = 0`, while the
    faithfulness metric (metrics_tito.deletion_insertion_curves_temporal) and the
    Occlusion/WinTSR baselines mask to the PER-FEATURE MEAN mu_f. On standardised data
    (HAPT) 0 ~ mu_f so it made no difference, but on [0,1]-scaled data (ICU/AMR, mu_f
    mean 0.229, median |0-mu_f|/sd_f = 0.47, up to 6.3 sd) the methods were probing the
    model with a DIFFERENT perturbation from the one they were scored on. Callers should
    now pass mask_value=mu_f; the 0.0 default preserves the legacy behaviour.
    """
    if mask_value is None:
        mask_value = 0.0
    if np.isscalar(mask_value):
        return torch.full((F,), float(mask_value), dtype=torch.float32)
    mv = torch.as_tensor(np.asarray(mask_value, dtype=np.float32))
    assert mv.shape == (F,), f"mask_value must be scalar or (F,)={F}, got {tuple(mv.shape)}"
    return mv


def _full_pred(X, model):
    """Unmasked prediction y_full (T_o,) as a float32 tensor.

    ADDED 2026-10-01: every solver below used to omit the full coalition (the unmasked
    input). The least-squares systems were then underdetermined and pinv's minimum-norm
    solution added an arbitrary per-output-step offset, so attributions plus bias did not
    sum to the prediction. The full coalition is now always included (local accuracy).
    """
    out = model.predict(x=X.unsqueeze(0).numpy(), verbose=0)
    return torch.as_tensor(np.asarray(out, dtype=np.float32).reshape(-1))

def TITOSHAP_App1(X, model, T, F, debug=False, mask_value=None):
    Yf = []
    parameter = _mask_vec(mask_value, F)
    y_full = _full_pred(X, model)

    for i in range(X.shape[1]):
        sample_withmask_entry = X.clone()
        sample_withmask_entry[:, i] = parameter[i]
        y_pred = model.predict(x=sample_withmask_entry.unsqueeze(0).numpy(), verbose=0)
        Yf.append(torch.tensor(y_pred))
    Y = torch.stack(Yf, dim=0).squeeze().transpose(0, 1)

    Y = Y[:T]
    if debug:
        print("Y [TxF]:", Y.shape)

    Z = torch.ones((T,F,F))
    for f in range(F):
        Z[:,f,f] = torch.zeros(T)
   
    if debug:
        print("zfs [TF+1xF]:", Z.permute((1,0,2)).reshape(T*F,F).shape)

    X = torch.vstack([Z.permute((1,0,2)).reshape(T*F,F), torch.ones(F)])
    # Full coalition: unmasked input, all cells + bias present.
    X = torch.cat([X, torch.ones((T*F+1, 1))], dim=1)          # (TF+1, F+1)
    Y = torch.cat([Y, y_full[:T, None]], dim=1)                 # (T, F+1)
    if debug:
        print("Xm:", X.shape)
    
    # phi = (Y@X.T)
    phi = Y @ torch.linalg.pinv(X)

    if debug:
        print(torch.linalg.norm(Y - phi @ X))
    
    return phi


def TITOSHAP_App1_cell_by_cell(X, model, T, F, debug=False, mask_value=None):
    """Cell-level SHAP: each (timestep, feature) cell is individually masked.
    Produces T*F forward passes; Phi in R^{T x (T*F + 1)} gives fine-grained
    attribution of each input cell on every output timestep.
    X: tensor (T, F) for a single patient (no batch dimension).
    """
    Yf = []
    parameter = _mask_vec(mask_value, F)
    y_full = _full_pred(X, model)

    for t in range(T):
        for f in range(F):
            sample_withmask_entry = X.clone()
            sample_withmask_entry[t, f] = parameter[f]
            y_pred = model.predict(x=sample_withmask_entry.unsqueeze(0).numpy(),
                                   verbose=0)
            Yf.append(torch.tensor(y_pred))

    # Y: (T*F, T_o) after stack+squeeze+transpose -> (T_o, T*F)
    Y = torch.stack(Yf, dim=0).squeeze()           # (T*F, T_o)
    if Y.dim() == 1:
        Y = Y.unsqueeze(1)
    Y = Y.transpose(0, 1)[:T]                      # (T, T*F)
    if debug:
        print("Y [T x T*F]:", Y.shape)

    # Coalition matrix X_cell: (T*F+1, T*F)
    # Column j has 0 at row j, 1 elsewhere (cell j is absent) + bias row of ones
    TF = T * F
    X_cell = torch.ones((TF + 1, TF))
    for j in range(TF):
        X_cell[j, j] = 0
    # Full coalition (square system): phi_j = y_full - y_{-j}, i.e. exactly Occlusion.
    X_cell = torch.cat([X_cell, torch.ones((TF + 1, 1))], dim=1)   # (TF+1, TF+1)
    Y = torch.cat([Y, y_full[:T, None]], dim=1)                     # (T, TF+1)
    if debug:
        print("X_cell [T*F+1 x T*F]:", X_cell.shape)

    # float64: float32 pinv on the (TF+1)^2 system is only accurate to ~1e-4.
    phi = Y.double() @ torch.linalg.pinv(X_cell.double())   # (T, T*F+1)

    if debug:
        print("Phi [T x T*F+1]:", phi.shape)
        print("Residual:", torch.linalg.norm(Y - phi @ X_cell).item())

    return phi



def TITOSHAP_App2(X, model, T, F, debug=False, mask_value=None):
    Yf = []
    parameter = _mask_vec(mask_value, F)
    y_full = _full_pred(X, model)

    for i in range(X.shape[1]):
        sample_withmask_entry = X.clone()
        sample_withmask_entry[:, i] = parameter[i]
        y_pred = model.predict(x=sample_withmask_entry.unsqueeze(0).numpy(), verbose=0)
        Yf.append(torch.tensor(y_pred))

    Y = torch.stack(Yf, dim=0).squeeze().transpose(0, 1)
    Y = Y[:T]
    if debug:
        print("Y [TxF]:", Y.shape)

    phi = []
    for ts in range(1,T+1,1):

        Taux = ts * F
        Z = torch.ones((Taux, F))
        for f in range(F):
            Z[f*ts:f*ts+ts, f] = 0
        # Bias row + full coalition column (previously both missing).
        Z = torch.cat([Z, torch.ones((1, F))], dim=0)              # (ts*F+1, F)
        Z = torch.cat([Z, torch.ones((Taux + 1, 1))], dim=1)       # (ts*F+1, F+1)
        y_t = torch.cat([Y[ts-1], y_full[ts-1:ts]])                 # (F+1,)

        phi.append(y_t @ torch.linalg.pinv(Z))                     # (ts*F+1,)
        
    return phi


########################################################################
########################################################################
######################## FUNCTIONS: APPROACH 3 #########################
########################################################################
########################################################################

def get_change_label(label):
    """LEGACY (pre-2026-12-17): index of the FIRST label switch. No longer used by App3/SMO,
    which now uses every switch via smo_chain_weights(). Kept only for old scripts."""
    c = np.where(np.diff(label) != 0)[0]
    if len(c) == 0:
        return np.nan, np.nan
    else:
        t = c[0] 
        return t, t + 1  


########################################################################
# SMO (App3) smoothness operator -- CORRECT version, 2026-12-17.
#
# Omega(Phi) = lambda * || diag(w) D Phi ||_F^2 = lambda * tr(Phi^T L Phi),
#   D in R^{(T_o-1) x T_o}: row t has +1 at t, -1 at t+1 (first difference over OUTPUT steps),
#   w_t = 1 iff output steps t and t+1 have the SAME class (for ALL t, not only the first
#         switch), so smoothness is enforced only where the model's output does not change,
#   L = D^T diag(w) D: Laplacian of the output-step chain with edges only where w_t = 1.
# A Phi that is constant over output steps (identical rows) is therefore NOT penalised
# (L 1 = 0). The previous operator S = I - Pu - Pd had rows a_t - a_{t+1} - a_{t-1}, which is
# not a difference operator (it penalised the magnitude of a constant Phi) and the
# stationarity condition used S where it must use S^T S.
#
# `label` (class per output step) is the MODEL's own thresholded prediction (p > 0.5), supplied by
# metrics_tito._attr_app3, so the explainer depends only on the model and not on ground truth.
########################################################################

def smo_chain_weights(label):
    """w in {0,1}^{T_o-1}: w_t = 1 iff label[t] == label[t+1]."""
    label = np.asarray(label).reshape(-1)
    return (label[1:] == label[:-1]).astype(np.float64)


def smo_chain_laplacian(label, T=None):
    """L = D^T diag(w) D (T_o x T_o, float64) and w. T_o = len(label) (or T if label is None)."""
    if label is None:
        label = np.zeros(T)
    label = np.asarray(label).reshape(-1)
    To = len(label)
    w = smo_chain_weights(label)
    L = np.zeros((To, To))
    for t in range(To - 1):
        if w[t]:
            L[t, t] += 1.0; L[t + 1, t + 1] += 1.0
            L[t, t + 1] -= 1.0; L[t + 1, t] -= 1.0
    return L, w


def smo_factor_Z(Z):
    """Eigendecomposition Z Z^T = V diag(s) V^T of the (TF+1)x(F+1) coalition matrix, via thin
    SVD (Z = V diag(sigma) W^T, s = sigma^2). Only the numerically nonzero eigenpairs are kept:
    the rest have s=0 and, since C = Yhat Z^T has no component there, give 0 in the min-norm
    solution. Computed once per instance and reused for every lambda."""
    Z = np.asarray(Z, dtype=np.float64)
    V, sig, _ = np.linalg.svd(Z, full_matrices=False)
    keep = sig > 1e-10 * max(sig.max(), 1e-300)
    return V[:, keep], sig[keep] ** 2


def smo_solve(Y, Z, L, lam, zfac=None, lfac=None, return_parts=False):
    """Minimum-norm solution of  lam * L Phi + Phi Z Z^T = Yhat Z^T  (Sylvester).

    L (T_o x T_o) and ZZ^T are both symmetric PSD AND singular, so scipy.solve_sylvester is
    ill-posed. With L = U diag(l) U^T, ZZ^T = V diag(s) V^T and C = Yhat Z^T:
        Phi~_ij = (U^T C V)_ij / (lam*l_i + s_j),   entries with zero denominator set to 0,
        Phi = U Phi~ V^T.
    This is the minimum-Frobenius-norm minimiser of ||Yhat - Phi Z||^2 + lam tr(Phi^T L Phi).
    lam = 0 gives Yhat pinv(Z), the min-norm App1-style solution."""
    Y = np.asarray(Y, dtype=np.float64); Z = np.asarray(Z, dtype=np.float64)
    if zfac is None:
        zfac = smo_factor_Z(Z)
    V, s = zfac
    if lfac is None:
        l, U = np.linalg.eigh(L)
        l = np.where(l < 1e-10, 0.0, l)
        lfac = (l, U)
    l, U = lfac
    C = Y @ Z.T                                    # (T_o, TF+1)
    Ct = U.T @ C @ V                               # (T_o, r)
    den = lam * l[:, None] + s[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        Pt = np.where(den > 0, Ct / den, 0.0)
    Phi = U @ Pt @ V.T
    return Phi


def smo_objective(Y, Z, L, lam, Phi):
    Y = np.asarray(Y, dtype=np.float64); Z = np.asarray(Z, dtype=np.float64)
    return float(np.sum((Y - Phi @ Z) ** 2) + lam * np.sum(Phi * (L @ Phi)))


# Function to get Y and X from model predictions
def get_YX(X, model, T, F, mask_value=None):
    Yf = []
    parameter = _mask_vec(mask_value, F)
    y_full = _full_pred(X, model)

    # Iterate over the feature dimensions to create masked inputs
    for i in range(X.shape[1]):
        sample_withmask_entry = X.clone()
        sample_withmask_entry[:, i] = parameter[i]
        y_pred = model.predict(x=sample_withmask_entry.unsqueeze(0).numpy(), verbose=0)
        Yf.append(torch.tensor(y_pred))

    # Stack predictions to form Y (T x F)
    Y = torch.stack(Yf, dim=0).squeeze().transpose(0, 1)
    Y = Y[:T]  # Truncate Y to T time steps
    print("Y [TxF]:", Y.shape)

    # zfs should be shaped to create X for dimensions T * F
    zfs = torch.ones((T, F, F))
    for f in range(F):
        zfs[:, f, f] = torch.zeros(T)
   
    # X should have dimensions (TF+1 x F) as (T*F, F), plus one row of ones at the bottom
    X = torch.cat([zfs.permute((1, 0, 2)).reshape(T * F, F), torch.ones((1, F))], dim=0)
    # Full coalition column (unmasked input), previously missing.
    X = torch.cat([X, torch.ones((T * F + 1, 1))], dim=1)          # (TF+1, F+1)
    Y = torch.cat([Y, y_full[:T, None]], dim=1)                     # (T, F+1)
    print("X [TF+1 x F]:", X.shape)

    return Y, X

########################################################################
######################## SGD with my function ##########################
########################################################################

# Function to compute the gradient of the SMO objective with respect to A using PyTorch.
# Objective: ||Y - A X||_F^2 + lambda tr(A^T L A);  gradient: 2 (A X - Y) X^T + 2 lambda L A.
def compute_gradient_app3(Y, A, X, L, lambda_value):
    return 2 * (A @ X - Y) @ X.T + 2 * lambda_value * (L @ A)

def _smo_L_torch(label, T, like):
    L, _ = smo_chain_laplacian(label, T)
    return torch.tensor(L, dtype=like.dtype, device=like.device)

# Gradient Descent to optimize A with fixed lambda (label = class per output step)
def gradient_descent_app3(Y, X, label, lambda_value, eta, num_iterations):
    T, F = Y.shape  # Dimensions of Y
    A = (1 / (T * T * F)) * torch.rand(T, T * F + 1, device=Y.device)  # A is T x (TF + 1)
    L = _smo_L_torch(label, T, A)
    for k in range(num_iterations):
        A -= eta * compute_gradient_app3(Y, A, X, L, lambda_value)
        if k % 100 == 0:
            loss = torch.norm(Y - A @ X, p='fro')**2 + lambda_value * torch.sum(A * (L @ A))
            print(f"Iteration {k}, Loss: {loss.item()}")
    final_loss = torch.norm(Y - A @ X, p='fro')**2 + lambda_value * torch.sum(A * (L @ A))
    return A, final_loss

# Function to optimize lambda by minimizing the loss
def optimize_lambda_app3(Y, X, label, eta, num_iterations, lambda_values):
    best_lambda = None
    best_loss = float('inf')
    best_A = None
    for lambda_value in lambda_values:
        print(f"=====> Testing lambda = {lambda_value}")
        A, final_loss = gradient_descent_app3(Y, X, label, lambda_value, eta, num_iterations)
        if final_loss < best_loss:
            best_loss = final_loss
            best_lambda = lambda_value
            best_A = A
    print(f"Best lambda: {best_lambda} with loss: {float(best_loss)}")
    return best_lambda, best_A


########################################################################
######################## SGD with torch ################################
########################################################################

# Gradient Descent to optimize A for a fixed lambda (autograd; label = class per output step)
def gradient_descent_torch_app3(Y, X, label, lambda_value, eta, num_iterations):
    T, F = Y.shape
    print(f"Learning rate: {eta}")
    L = _smo_L_torch(label, T, Y)
    A = (1/(T*T*F*1000))*torch.rand(T, T * F + 1, device=Y.device)  # A is T x (TF + 1)
    A.requires_grad_()
    for k in range(num_iterations):
        loss1 = torch.norm(Y - A @ X, p='fro')**2
        loss2 = torch.sum(A * (L @ A))          # tr(A^T L A) = ||diag(w) D A||_F^2
        loss = loss1 + lambda_value * loss2
        loss.backward()
        with torch.no_grad():
            A -= eta * A.grad
        A.grad = None
        if k % 100 == 0:
            print(f"Iteration {k}, Loss: {loss.item()}")
    return A, loss

# Function to optimize lambda by minimizing the loss
def optimize_lambda_torch_app3(Y, X, label, eta, num_iterations, lambda_values):
    best_lambda = None
    best_loss = float('inf')
    best_A = None
    for lambda_value in lambda_values:
        print(f"Testing lambda = {lambda_value}")
        A, final_loss = gradient_descent_torch_app3(Y, X, label, lambda_value, eta, num_iterations)
        if final_loss < best_loss:
            best_loss = final_loss
            best_lambda = lambda_value
            best_A = A
    print(f"Best lambda: {best_lambda} with loss: {float(best_loss)}")
    return best_lambda, best_A



############### PLOT REAL AND PREDICTED LABEL ####################
def plotHeatMap(y_test_or, y_pred, idx_pat, T, F, W, features):
    y_test_or_pat = y_test_or[idx_pat]
    y_pred_pat = y_pred[idx_pat]
    y_test_or_pat = list(y_test_or_pat[:T])
    y_pred_pat = list(np.round(y_pred_pat[:T]))

    # Plot figure
    plt.figure(figsize=(8, 6))
    x_values = list(range(1, T + 1))
    plt.plot(x_values, y_test_or_pat, color='red', label='Original label', marker='x')
    plt.plot(x_values, y_pred_pat, color='green', label='Predicted label', marker='*')
    plt.xticks(x_values, labels=x_values)
    plt.legend()
    plt.ylim(-0.05, 1)
    plt.grid(True)
    plt.show()

    ################ SHAP REPRESENTATION ##########################
    print("W.shape:",W.shape)
    W_re = W[:,:-1]
    print("W_re.shape:",W_re.shape)
    W_re = W_re.view(T, T, F)
    print("SHAPE SHAP VALUES: ", W_re.shape)

    for t in range(T):
        w = W_re[t]

        w_np = w.numpy() 
        plt.subplots(figsize=(8,14))
        heatmap = sns.heatmap(
            w_np.T,
            cmap='viridis',
            xticklabels=np.arange(T) + 1,  # Set x-axis tick labels to represent the second dimension
            yticklabels=features 
        )
        plt.title("Time Step " + str(t+1))
        plt.tight_layout()
        plt.show()
        
        
        
# Closed-form SMO solve (see smo_solve). `label` = class per output step (model prediction).
# Returns (Phi, L, w) -- Phi as a torch tensor in Y's dtype; the old (A, Pu, Pd) triple is gone.
def sylvester_funct(Y, X, label, T, F, lambda_value, _cache=None):
    L, w = smo_chain_laplacian(label, T)
    Y_np = Y.detach().cpu().numpy() if hasattr(Y, "detach") else np.asarray(Y)
    X_np = X.detach().cpu().numpy() if hasattr(X, "detach") else np.asarray(X)
    zfac = _cache.get("zfac") if _cache is not None else None
    if zfac is None:
        zfac = smo_factor_Z(X_np)
    lfac = _cache.get("lfac") if _cache is not None else None
    if lfac is None:
        l, U = np.linalg.eigh(L); lfac = (np.where(l < 1e-10, 0.0, l), U)
    if _cache is not None:
        _cache["zfac"], _cache["lfac"] = zfac, lfac
    Phi = smo_solve(Y_np, X_np, L, lambda_value, zfac=zfac, lfac=lfac)
    dt = Y.dtype if hasattr(Y, "dtype") and isinstance(Y, torch.Tensor) else torch.float32
    return torch.tensor(Phi, dtype=dt), L, w


# Optimization loop for lambda: pick the lambda with the smallest regularised objective
# ||Y - Phi Z||^2 + lambda tr(Phi^T L Phi) (same protocol as before). NOTE: the minimal value of
# this objective is non-decreasing in lambda, so this selects the smallest grid value.
def optimize_lambda_by_sylvester(Y, X, label, T, F, lambda_arr):
    best_loss = float('inf')
    best_lambda = None
    best_A = None
    cache = {}
    for lambda_value in lambda_arr:
        A, L, w = sylvester_funct(Y, X, label, T, F, lambda_value, _cache=cache)
        loss = smo_objective(Y.detach().numpy() if hasattr(Y, "detach") else Y,
                             X.detach().numpy() if hasattr(X, "detach") else X, L, lambda_value,
                             A.double().numpy())
        if loss < best_loss:
            best_loss = loss
            best_lambda = lambda_value
            best_A = A
    return best_lambda, best_A


########################################################################
########################################################################
######################## FUNCTIONS: APPROACH 4 #########################
########################################################################
########################################################################

def TITOSHAP_App4(X, model, T, F, rank=1, lr=1e-2, num_iter=2000, debug=False, mask_value=None):
    """Simplified Multi-Output SHAP via rank-R Kronecker decomposition.
    
    Decomposes the attribution matrix Phi as a sum of R rank-1 Kronecker products:
        Phi[t, :T*F] = sum_r kron(A_t_r[t], A_f_r[t])
    where A_t in R^{T x T} captures time-to-output attribution and
          A_f in R^{T x F} captures feature-to-output attribution.
    This factorisation reduces parameters from T*(T*F) to R*T*(T+F).
    """
    Y, X_mat = get_YX(X, model, T, F, mask_value=mask_value)   # Y: (T, F+1),  X_mat: (T*F+1, F+1)

    # Parameters: rank-R factors
    A_t = torch.randn(rank, T, T, dtype=torch.float32) * 0.01   # (R, T_o, T_i)
    A_f = torch.randn(rank, T, F, dtype=torch.float32) * 0.01   # (R, T_o, F)
    bias = torch.zeros(T, 1, dtype=torch.float32)                # (T_o, 1)
    A_t.requires_grad_(True)
    A_f.requires_grad_(True)
    bias.requires_grad_(True)

    optimizer = torch.optim.Adam([A_t, A_f, bias], lr=lr)

    for k in range(num_iter):
        optimizer.zero_grad()

        # Build Phi from rank-R Kronecker factors
        # kron(a, b) for vectors a in R^T, b in R^F -> R^{T*F}
        # Batched: A_t[r] (T_o, T) x A_f[r] (T_o, F)
        # -> outer product per output timestep: (T_o, T, F) -> (T_o, T*F)
        Phi_inner = sum(
            (A_t[r].unsqueeze(-1) * A_f[r].unsqueeze(-2)).reshape(T, T * F)
            for r in range(rank)
        )                                           # (T_o, T*F)
        Phi = torch.cat([Phi_inner, bias], dim=1)  # (T_o, T*F+1)

        loss = torch.norm(Y - Phi @ X_mat, p='fro') ** 2
        loss.backward()
        optimizer.step()

        if debug and k % 200 == 0:
            print(f"App4 iter {k:4d}  loss: {loss.item():.6f}")

    # Return detached factor matrices and final Phi
    with torch.no_grad():
        Phi_inner = sum(
            (A_t[r].unsqueeze(-1) * A_f[r].unsqueeze(-2)).reshape(T, T * F)
            for r in range(rank)
        )
        Phi_final = torch.cat([Phi_inner, bias], dim=1)

    if debug:
        print(f"App4 final residual: {torch.norm(Y - Phi_final @ X_mat).item():.6f}")

    return A_t.detach(), A_f.detach(), Phi_final.detach()


def select_lambda_by_sylvester_val(X_val_samples, labels_val, model, T, F, lambda_arr, n_val=20):
    """Select lambda using average reconstruction loss on held-out validation samples.

    Unlike optimize_lambda_by_sylvester (which picks lambda per sample using training loss),
    this function picks a single lambda across n_val validation samples, using held-out loss.

    X_val_samples: list or array of tensors/arrays, each shape (T, F)
    labels_val: list of scalar labels (0 or 1) for each val sample
    Returns: best_lambda (float)
    """
    best_lambda, best_avg_loss = lambda_arr[0], float('inf')
    for lam in lambda_arr:
        losses = []
        for i, (xv, lv) in enumerate(zip(X_val_samples[:n_val], labels_val[:n_val])):
            if not isinstance(xv, torch.Tensor):
                xv = torch.tensor(xv, dtype=torch.float32)
            Y_v, X_v = get_YX(xv, model, T, F)
            A, _, _ = sylvester_funct(Y_v, X_v, np.array([lv] * T), T, F, lam)
            losses.append(torch.norm(Y_v - A @ X_v, 'fro').item())
        avg = float(np.mean(losses))
        if avg < best_avg_loss:
            best_avg_loss, best_lambda = avg, lam
    return best_lambda