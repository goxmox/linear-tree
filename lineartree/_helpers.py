from functools import lru_cache
from numbers import Integral
from sklearn.base import ClassifierMixin, RegressorMixin, BaseEstimator, clone
from sklearn.utils.validation import (
    check_is_fitted, _check_sample_weight, check_X_y, check_array
)
from sklearn.preprocessing import PolynomialFeatures

from joblib import Parallel, delayed
import numpy as np

from math import ceil
from numba import njit

def _fit_polynomial_tree(estimator, X, y, sample_weight, n_samples, seed):
    rows = np.random.default_rng(seed).choice(len(X), n_samples, replace=False)
    tree = clone(estimator).set_params(random_state=seed)
    weights = None if sample_weight is None else sample_weight[rows]
    return tree.fit(X[rows], y[rows], sample_weight=weights), rows

def _cell_size(value, n):
    if not isinstance(value, Integral) and 0 < value <= 1:
        return ceil(n * value)
    if not isinstance(value, Integral) or not 1 <= value <= n:
        raise ValueError("Use a positive count up to n or a fraction in (0, 1].")
    return value

@lru_cache(maxsize=64)
def _basis(d, m):
    """Monomials and coefficient maps for differentiating along each axis."""
    poly = PolynomialFeatures(m).fit(np.zeros((1, d)))
    powers = poly.powers_.T
    j, k = np.nonzero(powers)
    return poly, k.reshape(d, -1), powers[j, k].reshape(d, -1)

@lru_cache(maxsize=128)
def _penalties(d, m, ridge):
    powers = _basis(d, m)[0].powers_
    return np.asarray(ridge)[powers.sum(axis=1)]

@lru_cache(maxsize=256)
def _active_terms(p, m, cols):
    """Return coefficient indices involving only retained variables."""
    keep = np.zeros((1, p))
    keep[0, list(cols)] = 1.

    return np.flatnonzero(_basis(p, m)[0].transform(keep)[0])

@njit(cache=True, nogil=True)
def _fast_cart_cut(x, order, features, w, wy, total,
                   box, probs, leaf, cap):

    n, d = x.shape
    widths = box[1] - box[0]

    best, t, j = 0., 0., -1

    for col in features:
        ix = order[:, col]
        v = x[ix, col]
        a, b = box[:, col]

        # Quantiles from the already sorted coordinate
        q = np.empty(len(probs) + 1)
        q[-1] = (a + b) / 2

        for h, p in enumerate(probs):
            u = (n - 1) * p
            k = int(u)
            f = u - k
            delta = v[k + 1] - v[k]

            q[h] = (
                v[k] + f * delta
                if f < 0.5
                else v[k + 1] - (1 - f) * delta
            )

        q.sort()

        # Extreme widths excluding the splitting coordinate
        lo, hi = np.inf, 0.

        for h in range(d):
            if h != col:
                lo = min(lo, widths[h])
                hi = max(hi, widths[h])

        weights = w[ix]
        sums = wy[ix]

        wl = np.cumsum(weights)
        wr = np.cumsum(weights[::-1])

        sl = np.cumsum(sums)
        sr = np.cumsum(sums[::-1])

        for cut in q:
            k = np.searchsorted(v, cut, side="right")

            if k < leaf or n - k < leaf or not a < cut < b:
                continue

            l, r = cut - a, b - cut

            if (max(hi, l) > cap * min(lo, l)
                    or max(hi, r) > cap * min(lo, r)):
                continue

            left = wl[k - 1]
            right = wr[n - k - 1]

            if left <= 0 or right <= 0:
                continue

            diff = sl[k - 1] / left - sr[n - k - 1] / right

            gain = (left / total) * (right / total) * diff**2

            if gain > best:
                best, t, j = gain, cut, col

    return t, j

def _leaf_rows(tree, X):
    """Route observations once and yield their leaf polynomial."""
    stack = [((), np.arange(len(X)))]

    while stack:
        path, rows = stack.pop()

        if path in tree.leaves_:
            yield rows, tree.leaves_[path]
            continue

        j, t = tree.splits_[path]
        left = X[rows, j] <= t

        if left.any():
            stack.append((
                path + ((j, "L", t),), rows[left]
            ))

        if not left.all():
            stack.append((
                path + ((j, "R", t),), rows[~left]
            ))

def _solve_ridge(Z, y, w, lam):
    if not np.all(lam[1:] > 0):
        sw = np.sqrt(w)

        if not lam.any():
            return np.linalg.lstsq(sw[:, None] * Z, sw * y, rcond=None)[0]

        return np.linalg.lstsq(
            np.vstack((sw[:, None] * Z, np.diag(np.sqrt(lam)))),
            np.r_[sw * y, np.zeros(len(lam))], rcond=None,
        )[0]

    if len(lam) - 1 > len(y):
        # Center only when the intercept is free. Otherwise include it in the dual.
        free = lam[0] == 0
        A = Z[:, 1:] if free else Z

        if free:
            mu = np.average(A, axis=0, weights=w)
            ybar = np.average(y, weights=w)
            A = A - mu
            y = y - ybar

        sw = np.sqrt(w)
        A = sw[:, None] * A
        B = A / (lam[1:] if free else lam)

        G = B @ A.T
        G.flat[::len(y) + 1] += 1

        beta = B.T @ np.linalg.solve(G, sw * y)

        return np.r_[ybar - mu @ beta, beta] if free else beta

    ZW = Z.T * w
    G = ZW @ Z

    G.flat[::len(lam) + 1] += lam

    return np.linalg.solve(G, ZW @ y)

class _PolynomialPredictor(RegressorMixin, BaseEstimator):
    def predict(self, X, alpha=None):
        """Predict a level or a partial derivative in the original coordinates."""
        check_is_fitted(self, "n_features_in_")

        if alpha is None:
            alpha = (0,) * self.n_features_in_

        return self.predict_many(X, [alpha])[:, 0]

    def predict_many(self, X, alphas):
        """Return columns in input order for a sequence or dict of multi-indices."""
        check_is_fitted(self, "n_features_in_")

        X = check_array(X, dtype=float)
        p = self.n_features_in_

        A = np.asarray(
            list(alphas.values()) if isinstance(alphas, dict) else alphas
        )

        if (X.shape[1] != p or A.ndim != 2 or A.shape[1] != p
                or (A < 0).any() or (A % 1).any()):
            raise ValueError("Expected one nonnegative derivative order per feature.")

        trees = getattr(self, "estimators_", (self,))
        order = A.sum(axis=1)
        groups = []

        for k in np.unique(order[order <= trees[0].local_degree]):
            cols = np.flatnonzero(order == k)

            axes = np.array([
                np.repeat(np.arange(p), a)
                for a in A[cols].astype(np.intp)
            ])

            groups.append((cols, axes))

        out = np.zeros((len(X), len(A)))

        if groups:
            for tree in trees:
                tree._predict_into(X, groups, out)

            out /= len(trees)

        return out