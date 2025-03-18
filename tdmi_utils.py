import numpy as np
from scipy.special import ndtri, psi
from scipy.stats import entropy

def mi(x, y, estimator="lin_est", indsample=None):
    """
    Compute the mutual information between two variables.

    Parameters:
        x (numpy.ndarray):
            The input data array for the first variable.
        y (numpy.ndarray):
            The input data array for the second variable.
        estimator (str, optional):
            The estimator used to compute the entropy.
            Options: 'lin_est', 'gcmi', 'cat_ent'. Default is 'lin_est'.
        indsample (numpy.ndarray or None, optional):
            An array of indices specifying the samples to consider.
            If None, all samples are used. Default is None.

    Returns:
        float: The mutual information value between the two variables.

    Notes:
        Mutual information measures the amount of information
        shared between two variables.
        It is computed by subtracting the joint entropy of the two variables
        from the sum of their individual entropies.
        If 'indsample' is provided, only the specified samples are used for computation.
    """

    x = np.atleast_2d(x)
    y = np.atleast_2d(y)

    if indsample is not None:
        x = x[:, indsample]
        y = y[:, indsample]

    xy = np.vstack((x, y))

    mutual_info = get_ent(y, estimator) + get_ent(x, estimator) - get_ent(xy, estimator)

    return mutual_info




def tdmi(x, y, m=1, estimator="lin_est", indsample=None):
    """
    Compute the time-delayed mutual information between two variables.

    Parameters:
        x (numpy.ndarray):
            The input data array for the first variable.
        y (numpy.ndarray):
            The input data array for the second variable.
        m (int, optional):
            The time delay between the variables. Default is 1.
        estimator (str, optional):
            The estimator used to compute the entropy.
            Options: 'lin_est', 'gcmi', 'cat_ent'. Default is 'lin_est'.
        indsample (numpy.ndarray or None, optional):
            An array of indices specifying the samples to consider.
            If None, all samples are used. Default is None.

    Returns:
        float: The time-delayed mutual information value between the two variables.

    Notes:
        Time-delayed mutual information measures the amount of information
        shared between two variables with a time delay.
        It is computed by calculating the mutual information
        between x(t) and y(t+m), where m is the time delay.
        If 'indsample' is provided, only the specified samples are used for computation.
    """

    x = np.atleast_2d(x)
    y = np.atleast_2d(y)

    t_d_mi = mi(x[:, :-m], y[:, m:], estimator, indsample=indsample)

    return t_d_mi


############################ UTILS FOR ENTROPY COMPUTATION #########################


# utils for gaussian copula based estimations
def ctransform(x):
    """
    Copula transformation (empirical CDF)
    Parameters
    ----------
    x : numpy.ndarray
        Data to be transformed.

    Returns
    -------
    numpy.ndarray
        The empirical CDF value along the first axis of x.
        Data is ranked and scaled within [0 1] (open interval).
    """

    xi = np.argsort(np.atleast_2d(x))
    xr = np.argsort(xi)
    cx = (xr + 1).astype(np.float64) / (xr.shape[-1] + 1)
    return cx


def copnorm(x):
    """
    Copula normalization

    Parameters
    ----------
    x : numpy.ndarray
        Input data. If x>2D normalization is performed on each
        dimension separately.

    Returns
    -------
    numpy.ndarray
        Standard normal samples with rank ordering preserved.
        Operates along the last axis.
    """

    cx = ndtri(ctransform(x))
    return cx




def ent_g(data, biascorrect=True):
    """
    Entropy of a continuous variable, with gaussian copula semi-parametric
    estimation

    Parameters
    ----------
    x : numpy.ndarray
        continuous variable with one or more dimensions. Columns of
        x correspond to samples, rows to dimensions/variables. (Samples last axis)
    biascorrect : bool (default=True)
        Specifies whether bias correction should be applied to
        computation of the entropy.

    Returns
    -------
    float
        Entropy of the input continuous variable with Gaussian copula estimation
        and bias correction.
    """
    data = np.atleast_2d(data)
    if data.ndim > 2:
        raise ValueError("x must be at most 2d")

    data1 = data.copy()
    x = copnorm(data1)
    x = x - x.mean(axis=1)[:, np.newaxis]

    # Ntrl = x.shape[1]
    nvarx, ntrl = x.shape
    ln2 = np.log(2)

    # demean data

    Cov = np.dot(x, x.T) / float(ntrl - 1)
    # submatrices of joint covariance

    chc = np.linalg.cholesky(Cov)

    # entropies in nats
    # normalizations cancel for cmi
    hx = np.sum(np.log(np.diagonal(chc))) + 0.5 * nvarx * (np.log(2 * np.pi) + 1.0)

    if biascorrect:
        psiterms = (
            psi((ntrl - np.arange(1, nvarx + 1).astype(float)) / 2.0) / 2.0
        )
        dterm = (ln2 - np.log(ntrl - 1.0)) / 2.0
        hx = hx - nvarx * dterm - psiterms.sum()

    return hx




def lin_ent(x, biascorrect=True):
    """
    Compute the entropy of a multivariate Gaussian variable X.

    Parameters
    ----------
    X : numpy.ndarray
        Gaussian variable with one or more dimensions. Each row
        represents a different dimension, and each column represents a
        different sample.

    Returns
    -------
    float
        The entropy of the multivariate Gaussian variable X.
    """

    # X is of shape (num var, num timepoints)
    x = np.atleast_2d(x)
    if x.ndim > 2:
        raise ValueError("x must be at most 2d")
    nvarx, ntrl = x.shape
    ln2 = np.log(2)

    # demean data
    x = x - x.mean(axis=1)[:, np.newaxis]

    Cov = np.dot(x, x.T) / float(ntrl - 1)
    # submatrices of joint covariance

    chc = np.linalg.cholesky(Cov)

    # entropies in nats
    # normalizations cancel for cmi
    hx = np.sum(np.log(np.diagonal(chc))) + 0.5 * nvarx * (np.log(2 * np.pi) + 1.0)

    if biascorrect:
        psiterms = (
            psi((ntrl - np.arange(1, nvarx + 1).astype(float)) / 2.0) / 2.0
        )
        dterm = (ln2 - np.log(ntrl - 1.0)) / 2.0
        hx = hx - nvarx * dterm - psiterms.sum()

    return hx



def get_entropy_scipy(X, base=2, axis=1):
    """
    Compute the entropy of a multivariate variable X.

    Parameters
    ----------
    X : numpy.ndarray
        Categorical variable with one or more dimensions.
        Each row represents a different dimension, and each column
        represents a different sample.

    Returns
    -------
    float
        The entropy of the multivariate categorical variable X.
        The entropy is estimated using the function scipy.stats.entropy()
    """

    if len(X.shape) == 1:
        ent = entropy(np.unique(X, return_counts=True)[1], base=base)
    else:
        ent = entropy(np.unique(X, return_counts=True, axis=axis)[1], base=base)

    return ent




def get_ent(X, estimator):
    """
    Compute the entropy of a multivariate variable X.

    Parameters
    ----------
    X : numpy.ndarray
        Variable with one or more dimensions. Each row represents
        a different dimension, and each column represents a different sample.

    Returns
    -------
    float
        The entropy of the multivariate variable X. Using the estimator
        given as input.
        Note: for continuous variables: "gcmi" and "lin_ent",
        for categorical variable "cat_ent"
    """

    if estimator == "lin_est":
        ent = lin_ent(X)
    elif estimator == "gcmi":
        ent = ent_g(X)
    elif estimator == "cat_ent":
        ent = get_entropy_scipy(X)
    else:
        print("Please use estimator out of the following - 'lin_est', 'gcmi' or 'cat_ent'")
        
    return ent


def autocorrelation(x, m=1, sub_mean=False):
    """
    Compute the temporal autocorrelation function 'C' of a time series x_t.
    C = <x_t x_{t+m}>_t. If 'sub_mean' is set to 'True', the square mean of
    x, <x>^2, is subtracted from C.

    Parameter:
    ----------
    x (list): the time series.

    m (int): time lag (default=1).

    sub_mean (bool): whether to subtract or not the square mean of x from the result
    ----------

    Return (float): the value of the temporal autocorrelation of x.
    """

    a = (np.dot(x[:-m], x[m:]) / (len(x)-1) ) 
    if sub_mean:
        a -= np.mean(x)**2
        
    return a



    
    