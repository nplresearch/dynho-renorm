"""
Mutual Information / Time-Delayed Mutual Information (TDMI)
for categorical / binary / Gaussian time series.

Estimator strategy for categorical variables (auto-selected per pair):
  - Miller-Madow  : when mean joint bin occupancy >= 5  (well-sampled regime)
  - Grassberger   : otherwise                           (sparse / high-K regime)

Null model  : circular-shift surrogate (preserves autocorrelations, destroys cross-signal temporal coupling).

Normalisation: NMI = MI / min(H(X),H(y)), giving NMI in [0,1].

Thresholding: the main 'mi' output is set to 0 when the z-score vs. the null
              distribution is below a user-defined threshold (default 3).
              The unthresholded shuffle-corrected value is always returned
              under 'mi_corrected' for inspection.
"""

import numpy as np
from typing import Sequence
from scipy.special import digamma


# ---------------------------------------------------------------------------
# Entropy estimators (all return nats; converted to requested base at top)
# ---------------------------------------------------------------------------

def _entropy_plugin_nats(counts: np.ndarray, n: int) -> float:
    """H_plugin = -sum(p_i log p_i), the maximum-likelihood ('naive') entropy
    estimator [nats]. This is the estimator scipy.stats.entropy(counts)
    computes; it is also the uncorrected core of the Miller-Madow estimator
    below, factored out here so both can share it."""
    probs = counts[counts > 0] / n
    return float(-np.sum(probs * np.log(probs)))
    

def _entropy_miller_madow(counts: np.ndarray, n: int) -> float:
    """H_MM = H_plugin + (K_obs - 1) / (2N)  [nats]"""
    k_obs    = np.sum(counts > 0)
    h_plugin = _entropy_plugin_nats(counts, n)
    return float(h_plugin + (k_obs - 1) / (2.0 * n))


def _entropy_grassberger(counts: np.ndarray, n: int) -> float:
    """H_G = log(N) - (1/N) * Σ n_i ψ(n_i)  [nats]"""
    c = counts[counts > 0].astype(float)
    return float(np.log(n) - np.sum(c * digamma(c)) / n)


def _estimate_entropy(counts: np.ndarray, n: int, n_possible_bins: int) -> float:
    """
    Auto-select estimator based on mean bin occupancy.
    mean_occupancy >= 5 -> Miller-Madow;  < 5 -> Grassberger.
    Returns entropy in nats.
    """
    mean_occ = n / n_possible_bins if n_possible_bins > 0 else n
    if mean_occ >= 5:
        return _entropy_miller_madow(counts, n)
    return _entropy_grassberger(counts, n)


# ---------------------------------------------------------------------------
# Vectorised counting
# ---------------------------------------------------------------------------

def _codes_and_entropy(x: np.ndarray) -> tuple[np.ndarray, float, int]:
    """
    Map a categorical array to integer codes [0, K) and compute its entropy.
    Fully vectorised via np.unique + np.bincount (no Counter, no hashing).
    Works for any categorical dtype x supports (int, float, str, ...), since
    np.unique -- not a value-dependent hash -- defines the code mapping.

    Returns (codes, entropy_nats, k_observed).
    """
    _, codes = np.unique(x, return_inverse=True)
    codes = codes.ravel()
    k = int(codes.max()) + 1 if codes.size else 0
    counts = np.bincount(codes, minlength=k).astype(float)
    n = len(x)
    h_nats = _estimate_entropy(counts, n, k)
    return codes, h_nats, k


def _joint_entropy_nats(xi: np.ndarray, yi: np.ndarray, kx: int, ky: int, n: int) -> float:
    """
    Joint entropy in nats given pre-computed integer codes for x and y.
    Joint bin index = xi * ky + yi, counted with a single bincount call --
    replaces the previous hash((a, b)) + Counter approach, which risked hash
    collisions on non-integer categorical types and was far slower.
    """
    joint_codes = xi * ky + yi
    counts = np.bincount(joint_codes, minlength=kx * ky).astype(float)
    return _estimate_entropy(counts, n, kx * ky)



# ---------------------------------------------------------------------------
# Mutual Information
# ---------------------------------------------------------------------------

def mutual_information(
    x:     Sequence,
    y:     Sequence,
    delay: int   = 0,
    base:  float = 2.0,
) -> dict:
    """
    Estimate MI(X; Y) or TDMI(X; Y, tau) for categorical / binary time series.

    Estimator is auto-selected per pair based on mean joint bin occupancy:
      - Miller-Madow  when occupancy >= 5  (well-sampled regime)
      - Grassberger   otherwise            (sparse / high-K regime)

    No normalisation is applied. Raw MI in the requested base is returned
    and clipped to zero to avoid meaningless negative values from estimator
    noise.

    Time-Delayed MI
    ---------------
    delay > 0 computes MI(x[t], y[t+delay]) via linear (non-wrapping)
    slicing:  x_t = x[:-delay],  y_t = y[delay:].

    Parameters
    ----------
    x, y  : Array-like, equal length. Integer / categorical values.
    delay : Time lag >= 0 in samples (default 0 = standard MI).
    base  : Logarithm base (default 2 -> bits, np.e -> nats).

    Returns
    -------
    dict with keys:
        'mi'        : MI estimate in the requested base, clipped to >= 0.
        'hx'        : Estimated H(X) in the requested base.
        'hy'        : Estimated H(Y) in the requested base.
        'estimator' : 'miller-madow' or 'grassberger'.
        'n_samples' : Effective number of samples after delay trimming.
    """
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()

    if len(x) != len(y):
        raise ValueError(
            f"x and y must have the same length (got {len(x)} vs {len(y)})."
        )
    if delay < 0:
        raise ValueError("delay must be >= 0.")
    if delay >= len(x):
        raise ValueError(
            f"delay ({delay}) must be smaller than series length ({len(x)})."
        )

    # --- Apply time delay (linear slice, no wrap-around) ---
    xt = x[:-delay] if delay > 0 else x
    yt = y[delay:]  if delay > 0 else y
    n_eff = len(xt)

    # Conversion factor: nats -> requested base
    log_base = np.log(base)

    # --- Codes + marginal entropies, computed once ---
    xi, hx_nats, kx = _codes_and_entropy(xt)
    yi, hy_nats, ky = _codes_and_entropy(yt)

    # --- Joint entropy + MI ---
    kxy          = kx * ky
    mean_occ     = n_eff / kxy if kxy > 0 else n_eff
    estimator_used = 'miller-madow' if mean_occ >= 5 else 'grassberger'

    hxy_nats    = _joint_entropy_nats(xi, yi, kx, ky, n_eff)
    mi_nats     = hx_nats + hy_nats - hxy_nats

    return {
        'mi':        max(mi_nats / log_base, 0.0),
        'hx':        hx_nats / log_base,
        'hy':        hy_nats / log_base,
        'estimator': estimator_used,
        'n_samples': n_eff,
    }




# ---------------------------------------------------------------------------
# tdmi for binary and gaussian variables
# ---------------------------------------------------------------------------



def tdmi_binary(x, y, base=2, delay=1):
    """
    Mutual information between two binary variables, computed via Miller-Madow estimator,
    which reduces to the plug-in estimator for binary variables and long enough time series.
    """
    mi_dict = mutual_information(x, y, delay=delay, base=base)
    return mi_dict['mi']


def tdmi_gauss(x, y, base=2, delay=1):
    """
    Mutual information between two Gaussian variables.
    """
    x1 = x[:-delay]
    x2 = y[delay:]

    rho = np.corrcoef(x1, x2)[0, 1]

    # numerical safety: clip rho into valid range
    rho = np.clip(rho, -1 + 1e-12, 1 - 1e-12)

    mi = -0.5 * np.log(1 - rho**2)

    return mi / np.log(base)



# ---------------------------------------------------------------------------
# Dynamical O-information
# ---------------------------------------------------------------------------



def dyn_o_info_tot(data, delay=1, base=2):
    """
    Calculates the total dynamical o_information of a dataset.
    Variabes are assumed to be binary.

    Parameters
    ----------
    data : numpy.ndarray
        The input data array of shape (N, M), where N is the number of variables
        and M is the number of samples.
    delay : int, optional
        The time delay between the variables. Default is 1.
    base : int
        The logarithmic base for the computation of entropies. Default is 2.
        
    Returns
    -------
    dyn_o : float
        The total dynamical o_information value.
    """
    X = np.asarray(data)
    X = X.T

    dyn_o = 0.

    for i in range(X.shape[1]):
        dyn_o += o_information_lagged_boot(X[:, i], np.delete(X, i, axis=1), m=delay, base=base)

    return dyn_o



def o_information_lagged_boot(Y, X, m=1, base=2):
    """
    Calculates the dynamical o_information of a dataset (binary variables).

    Parameters
    ----------
    Y : numpy.ndarray
        The input data array for the target variable.
    X : numpy.ndarray
        The input data array for the driver variables.
    m : int, optional
        The time delay between the variables. Default is 1.
    base : int
        The logarithmic base for the computation of entropies. Default is 2.

    Returns
    -------
    o : float
        The dynamical o_information value.

    """

    indstart = [0]
    chunklength = len(X[:, 0])
    if chunklength == 0:
        indsample = np.arange(len(Y))
    else:
        nchunks = int(np.floor(len(Y) / chunklength))
        indstart = indstart[0:nchunks]
        indsample = np.zeros(nchunks * chunklength)
        for istart in range(nchunks):
            indsample[(istart) * chunklength : (istart + 1) * chunklength] = np.arange(
                indstart[istart], indstart[istart] + chunklength
            )

    indsample = indsample.astype("int32")

    Y = Y[indsample]
    X = X[indsample, :]

    N, M = X.shape

    n = N - m
    X0 = np.zeros((n, m, M))
    Y0 = np.zeros((n, m))
    y = np.array([Y[m:]])
    for i in range(n):
        for j in range(m):
            Y0[i, j] = Y[m - j + i - 1]
            for k in range(M):
                X0[i, j, k] = X[m - j + i - 1, k]

    X0_reshaped = np.reshape(np.ravel(X0, order="F"), (n, m * M), order="F").T
    Y0 = Y0.T

    o = -(M - 1) * get_cmi(y, X0_reshaped, Y0, base=base)

    for k in range(M):
        X = np.delete(X0, k, axis=2)
        X_reshaped = np.reshape(np.ravel(X, order="F"), (n, m * (M - 1)), order="F").T
        o = o + get_cmi(y, X_reshaped, Y0, base=base)

    return o



def get_cmi(x, y, z, base=2):
    """Conditional Mutual Information between two variables
    conditioned on a third. Variables are assumed to be binary.

    Parameters
    ----------
    x : numpy.ndarray
        First variable samples, rows correspond to dimensions/variables.
        (Samples first axis)
    y : numpy.ndarray
        Second variable samples, rows correspond to dimensions/variables.
        (Samples first axis)
    z : numpy.ndarray
        Conditioning variable samples, rows correspond to dimensions/variables.
        (Samples first axis)
    base : float, int or None
        The logarithmic base to use for calculating the entropy.
        If None, the natural logarithm is used.
        Default is None.

    Returns
    -------
    MI : float
        The conditional mutual information between x and y conditioned on z.
    """

    x = np.atleast_2d(x)
    y = np.atleast_2d(y)
    z = np.atleast_2d(z)
    if x.ndim > 2 or y.ndim > 2 or z.ndim > 2:
        raise ValueError("x, y and z must be at most 2d")

    # joint variable
    xyz = np.vstack((x, y, z))
    xz = np.vstack((x, z))
    yz = np.vstack((y, z))

    HZ = entropy_binary(z, base=base)
    HXZ = entropy_binary(xz, base=base)
    HYZ = entropy_binary(yz, base=base)
    HXYZ = entropy_binary(xyz, base=base)

    MI = HXZ + HYZ - HXYZ - HZ
    
    return MI



def entropy_binary(X, base=2):
    """
    Compute the (plug-in / maximum-likelihood) entropy of a multivariate
    binary variable X.

    Parameters
    ----------
    X : numpy.ndarray
        Binary variable ({0, 1} entries) with one or more dimensions.
        Each row represents a different dimension, each column represents a different sample.
    base : float, int or None
        The logarithmic base to use for calculating the entropy. Default is 2.

    Returns
    -------
    ent : float
        The plug-in entropy of the multivariate binary variable X.

    Notes
    -----
    Since X is binary, each column (joint sample across dimensions) is
    losslessly packed into a single integer code via base-2 positional
    weights (row i contributes bit i).
    """
    X = np.atleast_2d(X)
    n_dims, n = X.shape
    if n == 0:
        return 0.0

    weights = (2 ** np.arange(n_dims, dtype=np.int64))[:, np.newaxis]
    codes = np.sum(X.astype(np.int64) * weights, axis=0)
    counts = np.unique(codes, return_counts=True)[1].astype(float)

    h_nats = _entropy_plugin_nats(counts, n)
    return h_nats / np.log(base)
