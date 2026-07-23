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
# Circular-shift surrogate
# ---------------------------------------------------------------------------

def _circular_shift(x: np.ndarray, min_shift: int) -> np.ndarray:
    """Roll x by a random amount in [min_shift, len(x) - min_shift].
    Works equally well on raw values or on integer code arrays: a circular
    shift permutes positions only, so shifting the codes is equivalent to
    shifting the underlying values (and is cheaper, since no re-mapping to
    codes is needed afterwards)."""
    n = len(x)
    if 2 * min_shift >= n:
        min_shift = n // 4
    return np.roll(x, np.random.randint(min_shift, n - min_shift))


# ---------------------------------------------------------------------------
# Mutual Information
# ---------------------------------------------------------------------------

def mutual_information(
    x:            Sequence,
    y:            Sequence,
    n_shuff:      int        = 0,
    delay:        int        = 0,
    base:         float      = 2.0,
    normalize:    bool       = True,
    z_threshold:  float      = 3.0,
    min_shift:    int        = 200,
    random_seed:  int | None = None,
) -> dict:
    """
    Estimate MI(X; Y) or TDMI(X; Y, tau) with optional shuffle-correction,
    normalisation, and z-score thresholding.

    Estimator is auto-selected per pair:
      - Miller-Madow  when mean joint bin occupancy >= 5
      - Grassberger   otherwise

    Thresholding
    ------------
    When n_shuff > 0, the main output 'mi' is set to 0 if the z-score
    (MI_obs - mean(MI_shuff)) / std(MI_shuff) is below z_threshold.
    This prevents spurious edges in a connectivity matrix from accumulating
    across the large number of pairs in a population recording.
    The unthresholded shuffle-corrected value is always returned under
    'mi_corrected' for inspection (may be negative).
    When n_shuff = 0 no z-score can be computed and 'mi' = max(MI_obs, 0).

    Normalisation
    -------------
    When normalize=True: NMI = MI / min(H(X), H(Y)), giving NMI in [0,1].
    Auto-suppressed when either variable is binary (because MI is already in [0,1]).

    Time-Delayed MI
    ---------------
    delay > 0 computes MI(x[t], y[t+delay]) via linear (non-wrapping)
    slicing: x_t = x[:-delay], y_t = y[delay:].

    Parameters
    ----------
    x, y         : Array-like, equal length. Integer / categorical values.
    n_shuff      : Number of circular-shift surrogates (0 = no correction).
    delay        : Time lag >= 0 in samples (default 0 = standard MI).
    base         : Logarithm base (default 2 -> bits, np.e -> nats).
    normalize    : Divide MI by min(H(X)H(Y)) to get NMI in [0,1]. Auto-suppressed
                   for binary variables (see above).
    z_threshold  : Minimum z-score for a non-zero 'mi' output (default 3).
                   Only active when n_shuff > 0.
    min_shift    : Minimum circular shift in samples (default 200 ~ 10 s
                   at 50 ms resolution).
    random_seed  : Optional integer seed for reproducibility.

    Returns
    -------
    dict with keys:
        'mi'            : Thresholded MI/NMI. Equal to max(mi_corrected, 0)
                          if z >= z_threshold, else 0. Use this to build the
                          connectivity matrix.
        'mi_corrected'  : Shuffle-corrected MI/NMI before thresholding
                          (may be negative). Returned regardless of z-score.
        'mi_observed'   : Raw observed MI/NMI before shuffle correction.
        'hx'            : Estimated H(X) in the requested base.
        'hy'            : Estimated H(Y) in the requested base.
        'mi_shuff_mean' : Mean surrogate MI/NMI, or None.
        'mi_shuff_std'  : Std of surrogate MI/NMI, or None.
        'mi_shuff_all'  : Array of all surrogate MI/NMI values, or None.
        'z_score'       : (MI_obs - shuff_mean) / shuff_std, or None.
        'significant'   : bool -- True if z >= z_threshold (or n_shuff == 0).
        'estimator'     : 'miller-madow' or 'grassberger'.
        'normalized'    : bool -- whether normalisation was actually applied.
        'n_samples'     : Effective number of samples after delay trimming.
    """
    if random_seed is not None:
        np.random.seed(random_seed)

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

    # --- Codes + marginal entropies, computed ONCE ---
    # kx/ky (observed cardinality) are reused below for the binary-
    # suppression check, instead of calling np.unique a second time.
    xi, hx_nats, kx = _codes_and_entropy(xt)
    yi, hy_nats, ky = _codes_and_entropy(yt)

    is_binary    = (kx <= 2) or (ky <= 2)
    do_normalize = normalize and not is_binary

    # --- Determine estimator used (for reporting) + joint/observed MI ---
    kxy       = kx * ky
    mean_occ  = n_eff / kxy if kxy > 0 else n_eff
    estimator_used = 'miller-madow' if mean_occ >= 5 else 'grassberger'

    hxy_nats     = _joint_entropy_nats(xi, yi, kx, ky, n_eff)
    mi_obs_nats  = hx_nats + hy_nats - hxy_nats

    mi_obs = mi_obs_nats / log_base
    hx     = hx_nats     / log_base
    hy     = hy_nats     / log_base

    def _normalise(mi_val: float) -> float:
        if do_normalize and hx > 0 and hy > 0:
            return mi_val / min(hx, hy)
        return mi_val

    mi_obs_out = _normalise(mi_obs)

    # --- No-shuffle path ---
    if n_shuff == 0:
        mi_out = max(mi_obs_out, 0.0)
        return {
            'mi':            mi_out,
            'mi_corrected':  mi_obs_out,
            'mi_observed':   mi_obs_out,
            'hx':            hx,
            'hy':            hy,
            'mi_shuff_mean': None,
            'mi_shuff_std':  None,
            'mi_shuff_all':  None,
            'z_score':       None,
            'significant':   True,    # no null model
            'estimator':     estimator_used,
            'normalized':    do_normalize,
            'n_samples':     n_eff,
        }

    # --- Shuffle null distribution ---
    # H(X) and H(Y) are invariant under circular-shifting, 
    # only the joint entropy needs to be recomputed per shuffle.
    # We also shift the integer *codes* yi directly rather than the raw
    # values, then bincount straight into the joint histogram -- no repeated
    # np.unique calls in the loop.
    shuff_mis = np.empty(n_shuff)
    for s in range(n_shuff):
        yi_shift       = _circular_shift(yi, min_shift)
        hxy_s_nats     = _joint_entropy_nats(xi, yi_shift, kx, ky, n_eff)
        mi_s_nats      = hx_nats + hy_nats - hxy_s_nats
        shuff_mis[s]   = _normalise(mi_s_nats / log_base)

    shuff_mean  = float(np.mean(shuff_mis))
    shuff_std   = float(np.std(shuff_mis, ddof=1))
    mi_corrected = mi_obs_out - shuff_mean
    z            = mi_corrected / shuff_std if shuff_std > 0 else np.nan

    significant = (not np.isnan(z)) and (z >= z_threshold)
    mi_out      = max(mi_corrected, 0.0) if significant else 0.0

    return {
        'mi':            mi_out,
        'mi_corrected':  mi_corrected,
        'mi_observed':   mi_obs_out,
        'hx':            hx,
        'hy':            hy,
        'mi_shuff_mean': shuff_mean,
        'mi_shuff_std':  shuff_std,
        'mi_shuff_all':  shuff_mis,
        'z_score':       z,
        'significant':   significant,
        'estimator':     estimator_used,
        'normalized':    do_normalize,
        'n_samples':     n_eff,
    }




# ---------------------------------------------------------------------------
# tdmi for binary and gaussian variables
# ---------------------------------------------------------------------------



def tdmi_binary(x, y, base=2, delay=1):
    """
    Mutual information between two binary variables, computed via Miller-Madow estimator,
    which reduces to the plug-in estimator for binary variables and long enough time series.
    """
    mi_dict = mutual_information(x, y, n_shuff=0, delay=delay, base=base, normalize=False)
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
