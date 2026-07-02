"""
Mutual Information / Time-Delayed Mutual Information (TDMI)
for categorical / binary time series from spiking neuron data.

Estimator strategy (auto-selected per pair):
  - Miller-Madow  : when mean joint bin occupancy >= 5  (well-sampled regime)
  - Grassberger   : otherwise                           (sparse / high-K regime)

Null model  : circular-shift surrogate (preserves autocorrelations,
              destroys cross-signal temporal coupling).

Normalisation: NMI = MI / min(H(X),H(y)), giving NMI in [0,1]. Auto-suppressed when
               either variable is binary (cardinality <= 2), since H(X) != H(Y)
               for two neurons with different firing rates.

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

def _entropy_miller_madow(counts: np.ndarray, n: int) -> float:
    """H_MM = H_plugin + (K_obs - 1) / (2N)  [nats]"""
    k_obs    = np.sum(counts > 0)
    probs    = counts[counts > 0] / n
    h_plugin = -np.sum(probs * np.log(probs))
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
# Burst exclusion
# ---------------------------------------------------------------------------

def burst_exclusion(
    data:           np.ndarray,
    threshold_std:  float = 3.0,
    min_spikes:     int   = 2,
    pad_samples:    int   = 1,
    min_remaining:  int   = 500,
) -> dict:
    """
    Remove time points dominated by network bursts from a spike-train matrix.

    Bursts are detected by thresholding the population-average firing rate
    (mean across neurons at each time bin). Time bins where the population
    rate exceeds  mean + threshold_std * std  are labelled as burst bins,
    optionally padded on both sides to also exclude the burst onset/offset.
    Neurons with fewer than `min_spikes` spikes in the surviving time points
    are flagged (not removed — the caller decides what to do with them).

    Parameters
    ----------
    data           : (N, T) binary array. Rows = neurons, columns = time bins.
    threshold_std  : Number of standard deviations above the mean population
                     rate used as the burst detection threshold (default 3.0).
    min_spikes     : Minimum number of spikes a neuron must have in the
                     surviving time points to be considered active (default 2).
                     Neurons below this are flagged in 'low_activity_neurons'.
    pad_samples    : Number of extra time bins to exclude on each side of a
                     detected burst bin, to capture onset/offset transients
                     (default 1, i.e. ±50 ms at 50 ms resolution).
    min_remaining  : Raise a warning (not an error) if fewer than this many
                     time points survive (default 500).

    Returns
    -------
    dict with keys:
        'data_clean'           : (N, T') array with burst bins removed.
        'kept_indices'         : 1-D array of surviving time-bin indices.
        'n_removed'            : Number of removed time bins.
        'fraction_removed'     : Fraction of total time removed.
        'burst_threshold'      : The actual firing-rate threshold used.
        'low_activity_neurons' : Indices of neurons with fewer than min_spikes
                                 spikes in the surviving data. These neurons
                                 carry no pairwise MI information and should
                                 be excluded from subsequent analysis.

    Notes
    -----
    - Burst exclusion will reduce spike counts but not increase cardinality,
      so Miller-Madow remains the appropriate estimator for binary data.
    - Neurons that fire *only* during bursts will become all-zeros after
      exclusion. They are identified via 'low_activity_neurons' so that
      the caller can drop them before computing the connectivity matrix.

    Example
    -------
    >>> result  = burst_exclusion(data, threshold_std=2.0, min_spikes=2)
    >>> data_clean = result['data_clean']
    >>> active     = np.setdiff1d(np.arange(data.shape[0]),
    ...                           result['low_activity_neurons'])
    >>> data_clean = data_clean[active, :]   # keep only active neurons
    """
    data = np.asarray(data)
    if data.ndim != 2:
        raise ValueError(f"data must be 2-D (N x T), got shape {data.shape}.")

    N, T = data.shape

    # --- Population-average firing rate across time ---
    pop_rate = data.mean(axis=0)          # shape (T,)
    mu       = pop_rate.mean()
    sigma    = pop_rate.std()
    threshold = mu + threshold_std * sigma

    # --- Detect burst bins ---
    is_burst = pop_rate > threshold       # shape (T,), bool

    # --- Pad: extend each burst bin by ±pad_samples ---
    if pad_samples > 0:
        from scipy.ndimage import binary_dilation
        struct    = np.ones(2 * pad_samples + 1, dtype=bool)
        is_burst  = binary_dilation(is_burst, structure=struct)

    # --- Surviving time bins ---
    kept_indices = np.where(~is_burst)[0]
    n_removed    = int(is_burst.sum())

    if len(kept_indices) < min_remaining:
        import warnings
        warnings.warn(
            f"Only {len(kept_indices)} time bins survive burst exclusion "
            f"(threshold_std={threshold_std}). Consider lowering threshold_std "
            f"or pad_samples.",
            RuntimeWarning,
        )

    data_clean = data[:, kept_indices]

    # --- Flag low-activity neurons ---
    spike_counts          = data_clean.sum(axis=1)
    low_activity_neurons  = np.where(spike_counts < min_spikes)[0]

    return {
        'data_clean':           data_clean,
        'kept_indices':         kept_indices,
        'n_removed':            n_removed,
        'fraction_removed':     n_removed / T,
        'burst_threshold':      float(threshold),
        'low_activity_neurons': low_activity_neurons,
    }


# ---------------------------------------------------------------------------
# Public MI API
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
    When normalize=True: NMI = MI / min(H(X), H(Y)), giving NMI in [0, 1].
    Auto-suppressed when either variable has cardinality <= 2 (binary
    neurons), since H(X) != H(Y) in general for different neurons.
    Check 'normalized' in the returned dict to confirm.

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
            'significant':   True,    # no null model, can't say otherwise
            'estimator':     estimator_used,
            'normalized':    do_normalize,
            'n_samples':     n_eff,
        }

    # --- Shuffle null distribution ---
    # H(X) and H(Y) are invariant under circular-shifting y (a shift permutes
    # positions, not values, so the marginal count distribution is
    # unchanged). Only the joint entropy needs to be recomputed per shuffle.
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
# Demo / smoke-test
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    rng = np.random.default_rng(42)
    T   = 6000

    # --- Burst exclusion demo ---
    print('=' * 60)
    print('Burst exclusion demo')
    print('=' * 60)
    N = 20
    # Simulate sparse binary data with two burst events
    data = (rng.random((N, T)) < 0.02).astype(int)
    for burst_t in [1000, 3500]:
        data[:, burst_t:burst_t+10] = (rng.random((N, 10)) < 0.8).astype(int)
    be = burst_exclusion(data, threshold_std=2.0, min_spikes=2, pad_samples=1)
    print(f'  Original T        : {T}')
    print(f'  Burst threshold   : {be["burst_threshold"]:.4f}')
    print(f'  Removed bins      : {be["n_removed"]}  '
          f'({100*be["fraction_removed"]:.1f} %)')
    print(f'  Surviving T\'      : {be["data_clean"].shape[1]}')
    print(f'  Low-activity neurons: {len(be["low_activity_neurons"])} '
          f'(indices: {be["low_activity_neurons"]})')

    print()
    print('=' * 60)
    print('Case 1 — Independent binary, shuffle + z-threshold=3')
    print('=' * 60)
    xb, yb = rng.integers(0, 2, T), rng.integers(0, 2, T)
    r = mutual_information(xb, yb, n_shuff=200, z_threshold=3.0, random_seed=0)
    print(f'  Estimator   : {r["estimator"]}')
    print(f'  Z-score     : {r["z_score"]:.2f}')
    print(f'  Significant : {r["significant"]}')
    print(f'  mi          : {r["mi"]:.5f}   [expect 0 — not significant]')
    print(f'  mi_corrected: {r["mi_corrected"]:.5f}')

    print()
    print('=' * 60)
    print('Case 2 — Coupled binary (10 % flip noise), z-threshold=3')
    print('=' * 60)
    xb2 = rng.integers(0, 2, T)
    yb2 = np.where(rng.random(T) < 0.1, 1 - xb2, xb2)
    r2  = mutual_information(xb2, yb2, n_shuff=200, z_threshold=3.0, random_seed=0)
    print(f'  Estimator   : {r2["estimator"]}')
    print(f'  Z-score     : {r2["z_score"]:.2f}')
    print(f'  Significant : {r2["significant"]}')
    print(f'  mi          : {r2["mi"]:.5f}   [expect > 0]')
    print(f'  mi_corrected: {r2["mi_corrected"]:.5f}')

    print()
    print('=' * 60)
    print('Case 3 — High-K TDMI (20-neuron aggregates, coupled), z-threshold=3')
    print('=' * 60)
    xm2 = rng.integers(0, 21, T)
    ym2 = np.clip(xm2 + rng.integers(-3, 4, T), 0, 20)
    r3  = mutual_information(xm2, ym2, delay=3, n_shuff=200,
                             z_threshold=3.0, random_seed=0)
    print(f'  Estimator   : {r3["estimator"]}')
    print(f'  Normalized  : {r3["normalized"]}')
    print(f'  Z-score     : {r3["z_score"]:.2f}')
    print(f'  Significant : {r3["significant"]}')
    print(f'  mi (NMI)    : {r3["mi"]:.5f}   [expect > 0, <= 1]')
    print(f'  mi_corrected: {r3["mi_corrected"]:.5f}')
