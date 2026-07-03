
import numpy as np
from sklearn.svm import LinearSVC

def my_map(X):

    # X has shape (N, 32) where N = number of challenge-response pairs
    N = X.shape[0]


    # Shape: (N, 32)
    X_pm = 1 - 2 * X   # vectorized over all N samples and all 32 bits


    X_even = X_pm[:, 0::2]   # shape (N, 16) — columns 0,2,4,...,30
    X_odd  = X_pm[:, 1::2]   # shape (N, 16) — columns 1,3,5,...,31


    # shape: (N, 16, 16)
    cross_products = X_even[:, :, None] * X_odd[:, None, :]

    # shape: (N, 256)
    group2 = cross_products.reshape(N, -1)


    X_mapped = np.concatenate([X_pm, group2], axis=1)  # shape (N, 288)

    return X_mapped


def my_params(X_train_raw=None, X_train_mapped=None, y_train=None):


    params = {
        'C':          0.5,           # Strong regularization fit (see above)
        'loss':       'squared_hinge',# Faster convergence than hinge
        'tol':        1e-3,           # Tight tolerance for accurate solution
        'max_iter':   5000,           # Enough iterations to converge reliably
        'dual':       False,          # Faster when n_samples > n_features
    }

    return params