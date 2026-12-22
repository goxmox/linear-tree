from typing import Iterable, List

import numpy as np

from sklearn.base import ClassifierMixin, RegressorMixin, BaseEstimator, clone
from sklearn.linear_model import Ridge
from sklearn.utils.validation import check_is_fitted, _check_sample_weight, check_X_y, check_array

from ._classes import _predict_branch
from ._classes import _LinearTree, _LinearBoosting, _LinearForest

from scipy.special import factorial
from sklearn.preprocessing import PolynomialFeatures

from joblib import Parallel, delayed

from math import ceil



class LinearTreeRegressor(_LinearTree, RegressorMixin):
    """A Linear Tree Regressor.

    A Linear Tree Regressor is a meta-estimator that combine the learning
    ability of Decision Tree and the predictive power of Linear Models.
    Like in tree-based algorithms, the received data are splitted according
    simple decision rules. The goodness of slits is evaluated in gain terms
    fitting linear models in each node. This implies that the models in the
    leaves are linear instead of constant approximations like in classical
    Decision Tree.

    Parameters
    ----------
    base_estimator : object
        The base estimator to fit on dataset splits.
        The base estimator must be a sklearn.linear_model.

    criterion : {"mse", "rmse", "mae", "poisson"}, default="mse"
        The function to measure the quality of a split. "poisson"
        requires ``y >= 0``.

    max_depth : int, default=5
        The maximum depth of the tree considering only the splitting nodes.
        A higher value implies a higher training time.

    min_samples_split : int or float, default=6
        The minimum number of samples required to split an internal node.
        The minimum valid number of samples in each node is 6.
        A lower value implies a higher training time.
        - If int, then consider `min_samples_split` as the minimum number.
        - If float, then `min_samples_split` is a fraction and
          `ceil(min_samples_split * n_samples)` are the minimum
          number of samples for each split.

    min_samples_leaf : int or float, default=0.1
        The minimum number of samples required to be at a leaf node.
        A split point at any depth will only be considered if it leaves at
        least `min_samples_leaf` training samples in each of the left and
        right branches.
        The minimum valid number of samples in each leaf is 3.
        A lower value implies a higher training time.
        - If int, then consider `min_samples_leaf` as the minimum number.
        - If float, then `min_samples_leaf` is a fraction and
          `ceil(min_samples_leaf * n_samples)` are the minimum
          number of samples for each node.

    max_bins : int, default=25
        The maximum number of bins to use to search the optimal split in each
        feature. Features with a small number of unique values may use less than
        ``max_bins`` bins. Must be lower than 120 and larger than 10.
        A higher value implies a higher training time.

    min_score_gain : float, default=0.0
        A node will be split if this split induces a decrease of the impurity
        greater than or equal to this value.

    categorical_features : int or array-like of int, default=None
        Indicates the categorical features.
        All categorical indices must be in `[0, n_features)`.
        Categorical features are used for splits but are not used in
        model fitting.
        More categorical features imply a higher training time.
        - None : no feature will be considered categorical.
        - integer array-like : integer indices indicating categorical
          features.
        - integer : integer index indicating a categorical
          feature.

    split_features : int or array-like of int, default=None
        Defines which features can be used to split on.
        All split feature indices must be in `[0, n_features)`.
        - None : All features will be used for splitting.
        - integer array-like : integer indices indicating splitting features.
        - integer : integer index indicating a single splitting feature.

    linear_features : int or array-like of int, default=None
        Defines which features are used for the linear model in the leaves.
        All linear feature indices must be in `[0, n_features)`.
        - None : All features except those in `categorical_features`
          will be used in the leaf models.
        - integer array-like : integer indices indicating features to
          be used in the leaf models.
        - integer : integer index indicating a single feature to be used
          in the leaf models.

    n_jobs : int, default=None
        The number of jobs to run in parallel for model fitting.
        ``None`` means 1 using one processor. ``-1`` means using all
        processors.

    Attributes
    ----------
    n_features_in_ : int
        The number of features when :meth:`fit` is performed.

    feature_importances_ : ndarray of shape (n_features, )
        Normalized total reduction of criteria by splitting features.

    n_targets_ : int
        The number of targets when :meth:`fit` is performed.

    Examples
    --------
    >>> from sklearn.linear_model import LinearRegression
    >>> from lineartree import LinearTreeRegressor
    >>> from sklearn.datasets import make_regression
    >>> X, y = make_regression(n_samples=100, n_features=4,
    ...                        n_informative=2, n_targets=1,
    ...                        random_state=0, shuffle=False)
    >>> regr = LinearTreeRegressor(base_estimator=LinearRegression())
    >>> regr.fit(X, y)
    >>> regr.predict([[0, 0, 0, 0]])
    array([8.8817842e-16])
    """
    def __init__(self, base_estimator, *, criterion='mse', max_depth=5,
                 min_samples_split=6, min_samples_leaf=0.1, max_bins=25,
                 min_score_gain=0.0, categorical_features=None,
                 split_features=None, linear_features=None, n_jobs=None,
                 local_degree: int = 3, derivative_degree: int = 2,
                 derivative_weights: List[float] = [0.0, 0.0],
                 max_features="sqrt",
                 random_state=None,
                 cart_splits=False,
                 max_aspect_ratio=None,
    ):

        self.base_estimator = base_estimator
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_bins = max_bins
        self.min_score_gain = min_score_gain
        self.categorical_features = categorical_features
        self.split_features: int | Iterable[int] = split_features
        self.linear_features = linear_features
        self.n_jobs = n_jobs

        self.local_degree = local_degree
        self.derivative_degree = derivative_degree
        self._polynomial = None
        self.max_features = max_features
        self.random_state = random_state
        self.derivative_weights = derivative_weights
        self.cart_splits = cart_splits
        self.max_aspect_ratio = max_aspect_ratio

    def _derivative_transform(self, X, alpha):
        powers = self._polynomial.powers_
        valid = np.all(powers >= alpha, axis=1)
        remaining = powers[valid] - alpha

        multiplier = np.prod(
            factorial(powers[valid]) / factorial(remaining),
            axis=1,
        )

        derivative = np.zeros(
            (X.shape[0], powers.shape[0]),
            dtype=float,
        )

        derivative[:, valid] = (
                np.prod(
                    X[:, None, :] ** remaining[None, :, :],
                    axis=2,
                )
                * multiplier
        )

        return derivative

    def fit(self, X, y, sample_weight=None):
        """Build a Linear Tree of a linear estimator from the training
        set (X, y).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The training input samples.

        y : array-like of shape (n_samples, ) or (n_samples, n_targets)
            Target values.

        sample_weight : array-like of shape (n_samples, ), default=None
            Sample weights. If None, then samples are equally weighted.
            Note that if the base estimator does not support sample weighting,
            the sample weights are still used to evaluate the splits.

        Returns
        -------
        self : object
        """
        self._rng = np.random.default_rng(self.random_state)

        reg_criterions = ('mse', 'rmse', 'mae', 'poisson')

        if self.criterion not in reg_criterions:
            raise ValueError("Regression tasks support only criterion in {}, "
                             "got '{}'.".format(reg_criterions, self.criterion))

        if self.max_aspect_ratio is not None and self.max_aspect_ratio < 2:
            raise ValueError("max_aspect_ratio must be at least 2 or None.")

        # Convert data (X is required to be 2d and indexable)
        X, y = self._validate_data(
            X, y,
            reset=True,
            accept_sparse=False,
            dtype='float64',
            force_all_finite=True,
            ensure_2d=True,
            allow_nd=False,
            multi_output=True,
            y_numeric=True,
        )
        if sample_weight is not None:
            sample_weight = _check_sample_weight(sample_weight, X)

        y_shape = np.shape(y)
        self.n_targets_ = y_shape[1] if len(y_shape) > 1 else 1
        if self.n_targets_ < 2:
            y = y.ravel()

        self._polynomial = PolynomialFeatures(
            degree=self.local_degree,
            include_bias=not self.base_estimator.fit_intercept,
        )

        # Z = self._polynomial.fit_transform(X)
        # powers = self._polynomial.powers_
        #
        # max_order = min(self.derivative_degree, self.local_degree - 1,)
        #
        # orders = powers.sum(axis=1)
        # alphas = powers[(orders >= 1) & (orders <= max_order)]
        #
        # derivative_basis = {}
        #
        # for alpha in alphas:
        #     derivative_basis[tuple(alpha)] = self._derivative_transform(X, alpha)
        #
        # self._fit(X, Z, derivative_basis, y, sample_weight)

        self._polynomial.fit(X)
        self._fit(X, None, {}, y, sample_weight)

        return self

    def predict(self, X, alpha=None):
        """Predict regression target for X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples.

        Returns
        -------
        pred : ndarray of shape (n_samples, ) or also (n_samples, n_targets) if
            multitarget regression.
            The predicted values.
        """
        check_is_fitted(self, attributes='_nodes')

        X = self._validate_data(
            X,
            reset=False,
            accept_sparse=False,
            dtype='float64',
            force_all_finite=True,
            ensure_2d=True,
            allow_nd=False,
            ensure_min_features=self.n_features_in_,

        )

        if alpha is None:
            alpha = (0,) * self.n_features_in_

        order = sum(alpha)

        if order > self.derivative_degree:
            raise ValueError(
                f"Derivative order {order} exceeds the fitted maximum "
                f"{self.derivative_degree}."
            )

        if order == 0:
            design = self._polynomial.transform(X)
        else:
            design = self._derivative_transform(X, np.asarray(alpha))

        prediction = np.zeros(len(X))

        for leaf in self._leaves.values():
            mask = _predict_branch(X, leaf.threshold)
            if not mask.any():
                continue

            centered = X[mask] - leaf.bounds.mean(axis=0)

            if order == 0:
                design = self._polynomial.transform(centered)
                prediction[mask] = leaf.model.predict(design)
            else:
                design = self._derivative_transform(
                    centered, np.asarray(alpha)
                )
                prediction[mask] = design @ np.ravel(leaf.model.coef_)

        return prediction


class LinearTreeClassifier(_LinearTree, ClassifierMixin):
    """A Linear Tree Classifier.

    A Linear Tree Classifier is a meta-estimator that combine the learning
    ability of Decision Tree and the predictive power of Linear Models.
    Like in tree-based algorithms, the received data are splitted according
    simple decision rules. The goodness of slits is evaluated in gain terms
    fitting linear models in each node. This implies that the models in the
    leaves are linear instead of constant approximations like in classical
    Decision Tree.

    Parameters
    ----------
    base_estimator : object
        The base estimator to fit on dataset splits.
        The base estimator must be a sklearn.linear_model.
        The selected base estimator is automatically substituted by a
        `~sklearn.dummy.DummyClassifier` when a dataset split
        is composed of unique labels.

    criterion : {"hamming", "crossentropy"}, default="hamming"
        The function to measure the quality of a split. `"crossentropy"`
        can be used only if `base_estimator` has `predict_proba` method.

    max_depth : int, default=5
        The maximum depth of the tree considering only the splitting nodes.
        A higher value implies a higher training time.

    min_samples_split : int or float, default=6
        The minimum number of samples required to split an internal node.
        The minimum valid number of samples in each node is 6.
        A lower value implies a higher training time.
        - If int, then consider `min_samples_split` as the minimum number.
        - If float, then `min_samples_split` is a fraction and
          `ceil(min_samples_split * n_samples)` are the minimum
          number of samples for each split.

    min_samples_leaf : int or float, default=0.1
        The minimum number of samples required to be at a leaf node.
        A split point at any depth will only be considered if it leaves at
        least `min_samples_leaf` training samples in each of the left and
        right branches.
        The minimum valid number of samples in each leaf is 3.
        A lower value implies a higher training time.
        - If int, then consider `min_samples_leaf` as the minimum number.
        - If float, then `min_samples_leaf` is a fraction and
          `ceil(min_samples_leaf * n_samples)` are the minimum
          number of samples for each node.

    max_bins : int, default=25
        The maximum number of bins to use to search the optimal split in each
        feature. Features with a small number of unique values may use less than
        ``max_bins`` bins. Must be lower than 120 and larger than 10.
        A higher value implies a higher training time.

    min_impurity_decrease : float, default=0.0
        A node will be split if this split induces a decrease of the impurity
        greater than or equal to this value.

    categorical_features : int or array-like of int, default=None
        Indicates the categorical features.
        All categorical indices must be in `[0, n_features)`.
        Categorical features are used for splits but are not used in
        model fitting.
        More categorical features imply a higher training time.
        - None : no feature will be considered categorical.
        - integer array-like : integer indices indicating categorical
          features.
        - integer : integer index indicating a categorical
          feature.

    split_features : int or array-like of int, default=None
        Defines which features can be used to split on.
        All split feature indices must be in `[0, n_features)`.
        - None : All features will be used for splitting.
        - integer array-like : integer indices indicating splitting features.
        - integer : integer index indicating a single splitting feature.

    linear_features : int or array-like of int, default=None
        Defines which features are used for the linear model in the leaves.
        All linear feature indices must be in `[0, n_features)`.
        - None : All features except those in `categorical_features`
          will be used in the leaf models.
        - integer array-like : integer indices indicating features to
          be used in the leaf models.
        - integer : integer index indicating a single feature to be used
          in the leaf models.

    n_jobs : int, default=None
        The number of jobs to run in parallel for model fitting.
        ``None`` means 1 using one processor. ``-1`` means using all
        processors.

    Attributes
    ----------
    n_features_in_ : int
        The number of features when :meth:`fit` is performed.

    feature_importances_ : ndarray of shape (n_features, )
        Normalized total reduction of criteria by splitting features.

    classes_ : ndarray of shape (n_classes, )
        A list of class labels known to the classifier.

    Examples
    --------
    >>> from sklearn.linear_model import RidgeClassifier
    >>> from lineartree import LinearTreeClassifier
    >>> from sklearn.datasets import make_classification
    >>> X, y = make_classification(n_samples=100, n_features=4,
    ...                            n_informative=2, n_redundant=0,
    ...                            random_state=0, shuffle=False)
    >>> clf = LinearTreeClassifier(base_estimator=RidgeClassifier())
    >>> clf.fit(X, y)
    >>> clf.predict([[0, 0, 0, 0]])
    array([1])
    """
    def __init__(self, base_estimator, *, criterion='hamming', max_depth=5,
                 min_samples_split=6, min_samples_leaf=0.1, max_bins=25,
                 min_impurity_decrease=0.0, categorical_features=None,
                 split_features=None, linear_features=None, n_jobs=None):

        self.base_estimator = base_estimator
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_bins = max_bins
        self.min_impurity_decrease = min_impurity_decrease
        self.categorical_features = categorical_features
        self.split_features = split_features
        self.linear_features = linear_features
        self.n_jobs = n_jobs

    def fit(self, X, y, sample_weight=None):
        """Build a Linear Tree of a linear estimator from the training
        set (X, y).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The training input samples.

        y : array-like of shape (n_samples, )
            Target values.

        sample_weight : array-like of shape (n_samples, ), default=None
            Sample weights. If None, then samples are equally weighted.
            Note that if the base estimator does not support sample weighting,
            the sample weights are still used to evaluate the splits.

        Returns
        -------
        self : object
        """
        clas_criterions = ('hamming', 'crossentropy')

        if self.criterion not in clas_criterions:
            raise ValueError("Classification tasks support only criterion in {}, "
                             "got '{}'.".format(clas_criterions, self.criterion))

        if (not hasattr(self.base_estimator, 'predict_proba') and
                self.criterion == 'crossentropy'):
            raise ValueError("The 'crossentropy' criterion requires a base_estimator "
                             "with predict_proba method.")

        # Convert data (X is required to be 2d and indexable)
        X, y = self._validate_data(
            X, y,
            reset=True,
            accept_sparse=False,
            dtype='float32',
            force_all_finite=True,
            ensure_2d=True,
            allow_nd=False,
            multi_output=False,
        )
        if sample_weight is not None:
            sample_weight = _check_sample_weight(sample_weight, X)

        self.classes_ = np.unique(y)
        self._fit(X, y, sample_weight)

        return self

    def predict(self, X):
        """Predict class for X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples.

        Returns
        -------
        pred : ndarray of shape (n_samples, )
            The predicted classes.
        """
        check_is_fitted(self, attributes='_nodes')

        X = self._validate_data(
            X,
            reset=False,
            accept_sparse=False,
            dtype='float32',
            force_all_finite=True,
            ensure_2d=True,
            allow_nd=False,
            ensure_min_features=self.n_features_in_
        )

        pred = np.empty(X.shape[0], dtype=self.classes_.dtype)

        for L in self._leaves.values():

            mask = _predict_branch(X, L.threshold)
            if (~mask).all():
                continue

            pred[mask] = L.model.predict(X[np.ix_(mask, self._linear_features)])

        return pred

    def predict_proba(self, X):
        """Predict class probabilities for X.

        If base estimators do not implement a ``predict_proba`` method,
        then the one-hot encoding of the predicted class is returned.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples.

        Returns
        -------
        pred : ndarray of shape (n_samples, n_classes)
            The class probabilities of the input samples. The order of the
            classes corresponds to that in the attribute :term:`classes_`.
        """
        check_is_fitted(self, attributes='_nodes')

        X = self._validate_data(
            X,
            reset=False,
            accept_sparse=False,
            dtype='float32',
            force_all_finite=True,
            ensure_2d=True,
            allow_nd=False,
            ensure_min_features=self.n_features_in_
        )

        pred = np.zeros((X.shape[0], len(self.classes_)))

        if hasattr(self.base_estimator, 'predict_proba'):
            for L in self._leaves.values():

                mask = _predict_branch(X, L.threshold)
                if (~mask).all():
                    continue

                pred[np.ix_(mask, np.isin(self.classes_, L.classes))] = \
                    L.model.predict_proba(X[np.ix_(mask, self._linear_features)])

        else:
            pred_class = self.predict(X)
            class_to_int = dict(map(reversed, enumerate(self.classes_)))
            pred_class = np.array([class_to_int[i] for i in pred_class])
            pred[np.arange(X.shape[0]), pred_class] = 1

        return pred

    def predict_log_proba(self, X):
        """Predict class log-probabilities for X.

        If base estimators do not implement a ``predict_log_proba`` method,
        then the logarithm of the one-hot encoded predicted class is returned.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples.

        Returns
        -------
        pred : ndarray of shape (n_samples, n_classes)
            The class log-probabilities of the input samples. The order of the
            classes corresponds to that in the attribute :term:`classes_`.
        """
        return np.log(self.predict_proba(X))


class LinearBoostRegressor(_LinearBoosting, RegressorMixin):
    """A Linear Boosting Regressor.

    A Linear Boosting Regressor is an iterative meta-estimator that starts
    with a linear regressor, and model the residuals through decision trees.
    At each iteration, the path leading to highest error (i.e. the worst leaf)
    is added as a new binary variable to the base model. This kind of Linear
    Boosting can be considered as an improvement over general linear models
    since it enables incorporating non-linear features by residuals modeling.

    Parameters
    ----------
    base_estimator : object
        The base estimator iteratively fitted.
        The base estimator must be a sklearn.linear_model.

    loss : {"linear", "square", "absolute", "exponential"}, default="linear"
        The function used to calculate the residuals of each sample.

    n_estimators : int, default=10
        The number of boosting stages to perform. It corresponds to the number
        of the new features generated.

    max_depth : int, default=3
        The maximum depth of the tree. If None, then nodes are expanded until
        all leaves are pure or until all leaves contain less than
        min_samples_split samples.

    min_samples_split : int or float, default=2
        The minimum number of samples required to split an internal node:

        - If int, then consider `min_samples_split` as the minimum number.
        - If float, then `min_samples_split` is a fraction and
          `ceil(min_samples_split * n_samples)` are the minimum
          number of samples for each split.

    min_samples_leaf : int or float, default=1
        The minimum number of samples required to be at a leaf node.
        A split point at any depth will only be considered if it leaves at
        least ``min_samples_leaf`` training samples in each of the left and
        right branches.  This may have the effect of smoothing the model,
        especially in regression.

        - If int, then consider `min_samples_leaf` as the minimum number.
        - If float, then `min_samples_leaf` is a fraction and
          `ceil(min_samples_leaf * n_samples)` are the minimum
          number of samples for each node.

    min_weight_fraction_leaf : float, default=0.0
        The minimum weighted fraction of the sum total of weights (of all
        the input samples) required to be at a leaf node. Samples have
        equal weight when sample_weight is not provided.

    max_features : int, float or {"auto", "sqrt", "log2"}, default=None
        The number of features to consider when looking for the best split:

        - If int, then consider `max_features` features at each split.
        - If float, then `max_features` is a fraction and
          `int(max_features * n_features)` features are considered at each
          split.
        - If "auto", then `max_features=n_features`.
        - If "sqrt", then `max_features=sqrt(n_features)`.
        - If "log2", then `max_features=log2(n_features)`.
        - If None, then `max_features=n_features`.

        Note: the search for a split does not stop until at least one
        valid partition of the node samples is found, even if it requires to
        effectively inspect more than ``max_features`` features.

    random_state : int, RandomState instance or None, default=None
        Controls the randomness of the estimator.

    max_leaf_nodes : int, default=None
        Grow a tree with ``max_leaf_nodes`` in best-first fashion.
        Best nodes are defined as relative reduction in impurity.
        If None then unlimited number of leaf nodes.

    min_impurity_decrease : float, default=0.0
        A node will be split if this split induces a decrease of the impurity
        greater than or equal to this value.

    ccp_alpha : non-negative float, default=0.0
        Complexity parameter used for Minimal Cost-Complexity Pruning. The
        subtree with the largest cost complexity that is smaller than
        ``ccp_alpha`` will be chosen. By default, no pruning is performed. See
        :ref:`minimal_cost_complexity_pruning` for details.

    Attributes
    ----------
    n_features_in_ : int
        The number of features when :meth:`fit` is performed.

    n_features_out_ : int
        The total number of features used to fit the base estimator in the
        last iteration. The number of output features is equal to the sum
        of n_features_in_ and n_estimators.

    coef_ : array of shape (n_features_out_, ) or (n_targets, n_features_out_)
        Estimated coefficients for the linear regression problem.
        If multiple targets are passed during the fit (y 2D), this is a
        2D array of shape (n_targets, n_features_out_), while if only one target
        is passed, this is a 1D array of length n_features_out_.

    intercept_ : float or array of shape (n_targets, )
        Independent term in the linear model. Set to 0 if `fit_intercept = False`
        in `base_estimator`

    Examples
    --------
    >>> from sklearn.linear_model import LinearRegression
    >>> from lineartree import LinearBoostRegressor
    >>> from sklearn.datasets import make_regression
    >>> X, y = make_regression(n_samples=100, n_features=4,
    ...                        n_informative=2, n_targets=1,
    ...                        random_state=0, shuffle=False)
    >>> regr = LinearBoostRegressor(base_estimator=LinearRegression())
    >>> regr.fit(X, y)
    >>> regr.predict([[0, 0, 0, 0]])
    array([8.8817842e-16])

    References
    ----------
    Explainable boosted linear regression for time series forecasting.
    Authors: Igor Ilic, Berk Gorgulu, Mucahit Cevik, Mustafa Gokce Baydogan.
    (https://arxiv.org/abs/2009.09110)
    """
    def __init__(self, base_estimator, *, loss='linear', n_estimators=10,
                 max_depth=3, min_samples_split=2, min_samples_leaf=1,
                 min_weight_fraction_leaf=0.0, max_features=None,
                 random_state=None, max_leaf_nodes=None,
                 min_impurity_decrease=0.0, ccp_alpha=0.0):

        self.base_estimator = base_estimator
        self.loss = loss
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.max_leaf_nodes = max_leaf_nodes
        self.min_impurity_decrease = min_impurity_decrease
        self.ccp_alpha = ccp_alpha

    def fit(self, X, y, sample_weight=None):
        """Build a Linear Boosting from the training set (X, y).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The training input samples.

        y : array-like of shape (n_samples, ) or (n_samples, n_targets)
            Target values.

        sample_weight : array-like of shape (n_samples, ), default=None
            Sample weights.

        Returns
        -------
        self : object
        """
        reg_losses = ('linear', 'square', 'absolute', 'exponential')

        if self.loss not in reg_losses:
            raise ValueError("Regression tasks support only loss in {}, "
                             "got '{}'.".format(reg_losses, self.loss))

        # Convert data (X is required to be 2d and indexable)
        X, y = self._validate_data(
            X, y,
            reset=True,
            accept_sparse=False,
            dtype='float32',
            force_all_finite=True,
            ensure_2d=True,
            allow_nd=False,
            multi_output=True,
            y_numeric=True,
        )
        if sample_weight is not None:
            sample_weight = _check_sample_weight(sample_weight, X)

        y_shape = np.shape(y)
        n_targets = y_shape[1] if len(y_shape) > 1 else 1
        if n_targets < 2:
            y = y.ravel()
        self._fit(X, y, sample_weight)

        return self

    def predict(self, X):
        """Predict regression target for X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples.

        Returns
        -------
        pred : ndarray of shape (n_samples, ) or also (n_samples, n_targets) if
            multitarget regression.
            The predicted values.
        """
        check_is_fitted(self, attributes='base_estimator_')

        return self.base_estimator_.predict(self.transform(X))


class LinearBoostClassifier(_LinearBoosting, ClassifierMixin):
    """A Linear Boosting Classifier.

    A Linear Boosting Classifier is an iterative meta-estimator that starts
    with a linear classifier, and model the residuals through decision trees.
    At each iteration, the path leading to highest error (i.e. the worst leaf)
    is added as a new binary variable to the base model. This kind of Linear
    Boosting can be considered as an improvement over general linear models
    since it enables incorporating non-linear features by residuals modeling.

    Parameters
    ----------
    base_estimator : object
        The base estimator iteratively fitted.
        The base estimator must be a sklearn.linear_model.

    loss : {"hamming", "entropy"}, default="entropy"
        The function used to calculate the residuals of each sample.
        `"entropy"` can be used only if `base_estimator` has `predict_proba`
        method.

    n_estimators : int, default=10
        The number of boosting stages to perform. It corresponds to the number
        of the new features generated.

    max_depth : int, default=3
        The maximum depth of the tree. If None, then nodes are expanded until
        all leaves are pure or until all leaves contain less than
        min_samples_split samples.

    min_samples_split : int or float, default=2
        The minimum number of samples required to split an internal node:

        - If int, then consider `min_samples_split` as the minimum number.
        - If float, then `min_samples_split` is a fraction and
          `ceil(min_samples_split * n_samples)` are the minimum
          number of samples for each split.

    min_samples_leaf : int or float, default=1
        The minimum number of samples required to be at a leaf node.
        A split point at any depth will only be considered if it leaves at
        least ``min_samples_leaf`` training samples in each of the left and
        right branches.  This may have the effect of smoothing the model,
        especially in regression.

        - If int, then consider `min_samples_leaf` as the minimum number.
        - If float, then `min_samples_leaf` is a fraction and
          `ceil(min_samples_leaf * n_samples)` are the minimum
          number of samples for each node.

    min_weight_fraction_leaf : float, default=0.0
        The minimum weighted fraction of the sum total of weights (of all
        the input samples) required to be at a leaf node. Samples have
        equal weight when sample_weight is not provided.

    max_features : int, float or {"auto", "sqrt", "log2"}, default=None
        The number of features to consider when looking for the best split:

        - If int, then consider `max_features` features at each split.
        - If float, then `max_features` is a fraction and
          `int(max_features * n_features)` features are considered at each
          split.
        - If "auto", then `max_features=n_features`.
        - If "sqrt", then `max_features=sqrt(n_features)`.
        - If "log2", then `max_features=log2(n_features)`.
        - If None, then `max_features=n_features`.

        Note: the search for a split does not stop until at least one
        valid partition of the node samples is found, even if it requires to
        effectively inspect more than ``max_features`` features.

    random_state : int, RandomState instance or None, default=None
        Controls the randomness of the estimator.

    max_leaf_nodes : int, default=None
        Grow a tree with ``max_leaf_nodes`` in best-first fashion.
        Best nodes are defined as relative reduction in impurity.
        If None then unlimited number of leaf nodes.

    min_impurity_decrease : float, default=0.0
        A node will be split if this split induces a decrease of the impurity
        greater than or equal to this value.

    ccp_alpha : non-negative float, default=0.0
        Complexity parameter used for Minimal Cost-Complexity Pruning. The
        subtree with the largest cost complexity that is smaller than
        ``ccp_alpha`` will be chosen. By default, no pruning is performed. See
        :ref:`minimal_cost_complexity_pruning` for details.

    Attributes
    ----------
    n_features_in_ : int
        The number of features when :meth:`fit` is performed.

    n_features_out_ : int
        The total number of features used to fit the base estimator in the
        last iteration. The number of output features is equal to the sum
        of n_features_in_ and n_estimators.

    coef_ : ndarray of shape (1, n_features_out_) or (n_classes, n_features_out_)
        Coefficient of the features in the decision function.

    intercept_ : float or array of shape (n_classes, )
        Independent term in the linear model. Set to 0 if `fit_intercept = False`
        in `base_estimator`

    classes_ : ndarray of shape (n_classes, )
        A list of class labels known to the classifier.

    Examples
    --------
    >>> from sklearn.linear_model import RidgeClassifier
    >>> from lineartree import LinearBoostClassifier
    >>> from sklearn.datasets import make_classification
    >>> X, y = make_classification(n_samples=100, n_features=4,
    ...                            n_informative=2, n_redundant=0,
    ...                            random_state=0, shuffle=False)
    >>> clf = LinearBoostClassifier(base_estimator=RidgeClassifier())
    >>> clf.fit(X, y)
    >>> clf.predict([[0, 0, 0, 0]])
    array([1])

    References
    ----------
    Explainable boosted linear regression for time series forecasting.
    Authors: Igor Ilic, Berk Gorgulu, Mucahit Cevik, Mustafa Gokce Baydogan.
    (https://arxiv.org/abs/2009.09110)
    """
    def __init__(self, base_estimator, *, loss='hamming', n_estimators=10,
                 max_depth=3, min_samples_split=2, min_samples_leaf=1,
                 min_weight_fraction_leaf=0.0, max_features=None,
                 random_state=None, max_leaf_nodes=None,
                 min_impurity_decrease=0.0, ccp_alpha=0.0):

        self.base_estimator = base_estimator
        self.loss = loss
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.max_leaf_nodes = max_leaf_nodes
        self.min_impurity_decrease = min_impurity_decrease
        self.ccp_alpha = ccp_alpha

    def fit(self, X, y, sample_weight=None):
        """Build a Linear Boosting from the training set (X, y).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The training input samples.

        y : array-like of shape (n_samples, )
            Target values.

        sample_weight : array-like of shape (n_samples, ), default=None
            Sample weights.

        Returns
        -------
        self : object
        """
        clas_losses = ('hamming', 'entropy')

        if self.loss not in clas_losses:
            raise ValueError("Classification tasks support only loss in {}, "
                             "got '{}'.".format(clas_losses, self.loss))

        if (not hasattr(self.base_estimator, 'predict_proba') and
                self.loss == 'entropy'):
            raise ValueError("The 'entropy' loss requires a base_estimator "
                             "with predict_proba method.")

        # Convert data (X is required to be 2d and indexable)
        X, y = self._validate_data(
            X, y,
            reset=True,
            accept_sparse=False,
            dtype='float32',
            force_all_finite=True,
            ensure_2d=True,
            allow_nd=False,
            multi_output=False,
        )
        if sample_weight is not None:
            sample_weight = _check_sample_weight(sample_weight, X)

        self.classes_ = np.unique(y)
        self._fit(X, y, sample_weight)

        return self

    def predict(self, X):
        """Predict class for X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples.

        Returns
        -------
        pred : ndarray of shape (n_samples, )
            The predicted classes.
        """
        check_is_fitted(self, attributes='base_estimator_')

        return self.base_estimator_.predict(self.transform(X))

    def predict_proba(self, X):
        """Predict class probabilities for X.

        If base estimators do not implement a ``predict_proba`` method,
        then the one-hot encoding of the predicted class is returned.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples.

        Returns
        -------
        pred : ndarray of shape (n_samples, n_classes)
            The class probabilities of the input samples. The order of the
            classes corresponds to that in the attribute :term:`classes_`.
        """
        if hasattr(self.base_estimator, 'predict_proba'):
            check_is_fitted(self, attributes='base_estimator_')
            pred = self.base_estimator_.predict_proba(self.transform(X))

        else:
            pred_class = self.predict(X)
            pred = np.zeros((pred_class.shape[0], len(self.classes_)))
            class_to_int = dict(map(reversed, enumerate(self.classes_)))
            pred_class = np.array([class_to_int[v] for v in pred_class])
            pred[np.arange(pred_class.shape[0]), pred_class] = 1

        return pred

    def predict_log_proba(self, X):
        """Predict class log-probabilities for X.

        If base estimators do not implement a ``predict_log_proba`` method,
        then the logarithm of the one-hot encoded predicted class is returned.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples.

        Returns
        -------
        pred : ndarray of shape (n_samples, n_classes)
            The class log-probabilities of the input samples. The order of the
            classes corresponds to that in the attribute :term:`classes_`.
        """
        return np.log(self.predict_proba(X))


class LinearForestRegressor(_LinearForest, RegressorMixin):
    """"A Linear Forest Regressor.

    Linear forests generalizes the well known random forests by combining
    linear models with the same random forests.
    The key idea of linear forests is to use the strength of linear models
    to improve the nonparametric learning ability of tree-based algorithms.
    Firstly, a linear model is fitted on the whole dataset, then a random
    forest is trained on the same dataset but using the residuals of the
    previous steps as target. The final predictions are the sum of the raw
    linear predictions and the residuals modeled by the random forest.

    Parameters
    ----------
    base_estimator : object
        The linear estimator fitted on the raw target.
        The linear estimator must be a regressor from sklearn.linear_model.

    n_estimators : int, default=100
        The number of trees in the forest.

    max_depth : int, default=None
        The maximum depth of the tree. If None, then nodes are expanded until
        all leaves are pure or until all leaves contain less than
        min_samples_split samples.

    min_samples_split : int or float, default=2
        The minimum number of samples required to split an internal node:

        - If int, then consider `min_samples_split` as the minimum number.
        - If float, then `min_samples_split` is a fraction and
          `ceil(min_samples_split * n_samples)` are the minimum
          number of samples for each split.

    min_samples_leaf : int or float, default=1
        The minimum number of samples required to be at a leaf node.
        A split point at any depth will only be considered if it leaves at
        least ``min_samples_leaf`` training samples in each of the left and
        right branches.  This may have the effect of smoothing the model,
        especially in regression.

        - If int, then consider `min_samples_leaf` as the minimum number.
        - If float, then `min_samples_leaf` is a fraction and
          `ceil(min_samples_leaf * n_samples)` are the minimum
          number of samples for each node.

    min_weight_fraction_leaf : float, default=0.0
        The minimum weighted fraction of the sum total of weights (of all
        the input samples) required to be at a leaf node. Samples have
        equal weight when sample_weight is not provided.

    max_features : {"auto", "sqrt", "log2"}, int or float, default="auto"
        The number of features to consider when looking for the best split:

        - If int, then consider `max_features` features at each split.
        - If float, then `max_features` is a fraction and
          `round(max_features * n_features)` features are considered at each
          split.
        - If "auto", then `max_features=n_features`.
        - If "sqrt", then `max_features=sqrt(n_features)`.
        - If "log2", then `max_features=log2(n_features)`.
        - If None, then `max_features=n_features`.

        Note: the search for a split does not stop until at least one
        valid partition of the node samples is found, even if it requires to
        effectively inspect more than ``max_features`` features.

    max_leaf_nodes : int, default=None
        Grow trees with ``max_leaf_nodes`` in best-first fashion.
        Best nodes are defined as relative reduction in impurity.
        If None then unlimited number of leaf nodes.

    min_impurity_decrease : float, default=0.0
        A node will be split if this split induces a decrease of the impurity
        greater than or equal to this value.

    bootstrap : bool, default=True
        Whether bootstrap samples are used when building trees. If False, the
        whole dataset is used to build each tree.

    oob_score : bool, default=False
        Whether to use out-of-bag samples to estimate the generalization score.
        Only available if bootstrap=True.

    n_jobs : int, default=None
        The number of jobs to run in parallel. :meth:`fit`, :meth:`predict`,
        :meth:`decision_path` and :meth:`apply` are all parallelized over the
        trees. ``None`` means 1 unless in a :obj:`joblib.parallel_backend`
        context. ``-1`` means using all processors.

    random_state : int, RandomState instance or None, default=None
        Controls both the randomness of the bootstrapping of the samples used
        when building trees (if ``bootstrap=True``) and the sampling of the
        features to consider when looking for the best split at each node
        (if ``max_features < n_features``).

    ccp_alpha : non-negative float, default=0.0
        Complexity parameter used for Minimal Cost-Complexity Pruning. The
        subtree with the largest cost complexity that is smaller than
        ``ccp_alpha`` will be chosen. By default, no pruning is performed. See
        :ref:`minimal_cost_complexity_pruning` for details.

    max_samples : int or float, default=None
        If bootstrap is True, the number of samples to draw from X
        to train each base estimator.

        - If None (default), then draw `X.shape[0]` samples.
        - If int, then draw `max_samples` samples.
        - If float, then draw `max_samples * X.shape[0]` samples. Thus,
          `max_samples` should be in the interval `(0, 1]`.

    Attributes
    ----------
    n_features_in_ : int
        The number of features when :meth:`fit` is performed.

    feature_importances_ : ndarray of shape (n_features, )
        The impurity-based feature importances.
        The higher, the more important the feature.
        The importance of a feature is computed as the (normalized)
        total reduction of the criterion brought by that feature.  It is also
        known as the Gini importance.

    coef_ : array of shape (n_features, ) or (n_targets, n_features)
        Estimated coefficients for the linear regression problem.
        If multiple targets are passed during the fit (y 2D), this is a
        2D array of shape (n_targets, n_features), while if only one target
        is passed, this is a 1D array of length n_features.

    intercept_ : float or array of shape (n_targets,)
        Independent term in the linear model. Set to 0 if `fit_intercept = False`
        in `base_estimator`.

    base_estimator_ : object
        A fitted linear model instance.

    forest_estimator_ : object
        A fitted random forest instance.

    Examples
    --------
    >>> from sklearn.linear_model import LinearRegression
    >>> from lineartree import LinearForestRegressor
    >>> from sklearn.datasets import make_regression
    >>> X, y = make_regression(n_samples=100, n_features=4,
    ...                        n_informative=2, n_targets=1,
    ...                        random_state=0, shuffle=False)
    >>> regr = LinearForestRegressor(base_estimator=LinearRegression())
    >>> regr.fit(X, y)
    >>> regr.predict([[0, 0, 0, 0]])
    array([8.8817842e-16])

    References
    ----------
    Regression-Enhanced Random Forests.
    Authors: Haozhe Zhang, Dan Nettleton, Zhengyuan Zhu.
    (https://arxiv.org/abs/1904.10416)
    """
    def __init__(self, base_estimator, *, n_estimators=100,
                 max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 min_weight_fraction_leaf=0., max_features="auto",
                 max_leaf_nodes=None, min_impurity_decrease=0.,
                 bootstrap=True, oob_score=False, n_jobs=None,
                 random_state=None, ccp_alpha=0.0, max_samples=None):

        self.base_estimator = base_estimator
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_features = max_features
        self.max_leaf_nodes = max_leaf_nodes
        self.min_impurity_decrease = min_impurity_decrease
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.ccp_alpha = ccp_alpha
        self.max_samples = max_samples

    def fit(self, X, y, sample_weight=None):
        """Build a Linear Forest from the training set (X, y).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The training input samples.

        y : array-like of shape (n_samples, ) or (n_samples, n_targets)
            Target values.

        sample_weight : array-like of shape (n_samples, ), default=None
            Sample weights.

        Returns
        -------
        self : object
        """
        # Convert data (X is required to be 2d and indexable)
        X, y = self._validate_data(
            X, y,
            reset=True,
            accept_sparse=True,
            dtype='float32',
            force_all_finite=True,
            ensure_2d=True,
            allow_nd=False,
            multi_output=True,
            y_numeric=True,
        )
        if sample_weight is not None:
            sample_weight = _check_sample_weight(sample_weight, X)

        y_shape = np.shape(y)
        n_targets = y_shape[1] if len(y_shape) > 1 else 1
        if n_targets < 2:
            y = y.ravel()
        self._fit(X, y, sample_weight)

        return self

    def predict(self, X):
        """Predict regression target for X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples.

        Returns
        -------
        pred : ndarray of shape (n_samples, ) or also (n_samples, n_targets) if
            multitarget regression.
            The predicted values.
        """
        check_is_fitted(self, attributes='base_estimator_')

        X = self._validate_data(
            X,
            reset=False,
            accept_sparse=True,
            dtype='float32',
            force_all_finite=True,
            ensure_2d=True,
            allow_nd=False,
            ensure_min_features=self.n_features_in_
        )

        linear_pred = self.base_estimator_.predict(X)
        forest_pred = self.forest_estimator_.predict(X)

        return linear_pred + forest_pred


class LinearForestClassifier(_LinearForest, ClassifierMixin):
    """"A Linear Forest Classifier.

    Linear forests generalizes the well known random forests by combining
    linear models with the same random forests.
    The key idea of linear forests is to use the strength of linear models
    to improve the nonparametric learning ability of tree-based algorithms.
    Firstly, a linear model is fitted on the whole dataset, then a random
    forest is trained on the same dataset but using the residuals of the
    previous steps as target. The final predictions are the sum of the raw
    linear predictions and the residuals modeled by the random forest.

    For classification tasks the same approach used in regression context
    is adopted. The binary targets are transformed into logits using the
    inverse sigmoid function. A linear regression is fitted. A random forest
    regressor is trained to approximate the residulas from logits and linear
    predictions. Finally the sigmoid of the combinded predictions are taken
    to obtain probabilities.
    The multi-label scenario is carried out using OneVsRestClassifier.

    Parameters
    ----------
    base_estimator : object
        The linear estimator fitted on the raw target.
        The linear estimator must be a regressor from sklearn.linear_model.

    n_estimators : int, default=100
        The number of trees in the forest.

    max_depth : int, default=None
        The maximum depth of the tree. If None, then nodes are expanded until
        all leaves are pure or until all leaves contain less than
        min_samples_split samples.

    min_samples_split : int or float, default=2
        The minimum number of samples required to split an internal node:

        - If int, then consider `min_samples_split` as the minimum number.
        - If float, then `min_samples_split` is a fraction and
          `ceil(min_samples_split * n_samples)` are the minimum
          number of samples for each split.

    min_samples_leaf : int or float, default=1
        The minimum number of samples required to be at a leaf node.
        A split point at any depth will only be considered if it leaves at
        least ``min_samples_leaf`` training samples in each of the left and
        right branches.  This may have the effect of smoothing the model,
        especially in regression.

        - If int, then consider `min_samples_leaf` as the minimum number.
        - If float, then `min_samples_leaf` is a fraction and
          `ceil(min_samples_leaf * n_samples)` are the minimum
          number of samples for each node.

    min_weight_fraction_leaf : float, default=0.0
        The minimum weighted fraction of the sum total of weights (of all
        the input samples) required to be at a leaf node. Samples have
        equal weight when sample_weight is not provided.

    max_features : {"auto", "sqrt", "log2"}, int or float, default="auto"
        The number of features to consider when looking for the best split:

        - If int, then consider `max_features` features at each split.
        - If float, then `max_features` is a fraction and
          `round(max_features * n_features)` features are considered at each
          split.
        - If "auto", then `max_features=n_features`.
        - If "sqrt", then `max_features=sqrt(n_features)`.
        - If "log2", then `max_features=log2(n_features)`.
        - If None, then `max_features=n_features`.

        Note: the search for a split does not stop until at least one
        valid partition of the node samples is found, even if it requires to
        effectively inspect more than ``max_features`` features.

    max_leaf_nodes : int, default=None
        Grow trees with ``max_leaf_nodes`` in best-first fashion.
        Best nodes are defined as relative reduction in impurity.
        If None then unlimited number of leaf nodes.

    min_impurity_decrease : float, default=0.0
        A node will be split if this split induces a decrease of the impurity
        greater than or equal to this value.

    bootstrap : bool, default=True
        Whether bootstrap samples are used when building trees. If False, the
        whole dataset is used to build each tree.

    oob_score : bool, default=False
        Whether to use out-of-bag samples to estimate the generalization score.
        Only available if bootstrap=True.

    n_jobs : int, default=None
        The number of jobs to run in parallel. :meth:`fit`, :meth:`predict`,
        :meth:`decision_path` and :meth:`apply` are all parallelized over the
        trees. ``None`` means 1 unless in a :obj:`joblib.parallel_backend`
        context. ``-1`` means using all processors.

    random_state : int, RandomState instance or None, default=None
        Controls both the randomness of the bootstrapping of the samples used
        when building trees (if ``bootstrap=True``) and the sampling of the
        features to consider when looking for the best split at each node
        (if ``max_features < n_features``).

    ccp_alpha : non-negative float, default=0.0
        Complexity parameter used for Minimal Cost-Complexity Pruning. The
        subtree with the largest cost complexity that is smaller than
        ``ccp_alpha`` will be chosen. By default, no pruning is performed. See
        :ref:`minimal_cost_complexity_pruning` for details.

    max_samples : int or float, default=None
        If bootstrap is True, the number of samples to draw from X
        to train each base estimator.

        - If None (default), then draw `X.shape[0]` samples.
        - If int, then draw `max_samples` samples.
        - If float, then draw `max_samples * X.shape[0]` samples. Thus,
          `max_samples` should be in the interval `(0, 1]`.

    Attributes
    ----------
    n_features_in_ : int
        The number of features when :meth:`fit` is performed.

    feature_importances_ : ndarray of shape (n_features, )
        The impurity-based feature importances.
        The higher, the more important the feature.
        The importance of a feature is computed as the (normalized)
        total reduction of the criterion brought by that feature.  It is also
        known as the Gini importance.

    coef_ : ndarray of shape (1, n_features_out_)
        Coefficient of the features in the decision function.

    intercept_ : float
        Independent term in the linear model. Set to 0 if `fit_intercept = False`
        in `base_estimator`.

    classes_ : ndarray of shape (n_classes, )
        A list of class labels known to the classifier.

    base_estimator_ : object
        A fitted linear model instance.

    forest_estimator_ : object
        A fitted random forest instance.

    Examples
    --------
    >>> from sklearn.linear_model import LinearRegression
    >>> from lineartree import LinearForestClassifier
    >>> from sklearn.datasets import make_classification
    >>> X, y = make_classification(n_samples=100, n_classes=2, n_features=4,
    ...                            n_informative=2, n_redundant=0,
    ...                            random_state=0, shuffle=False)
    >>> clf = LinearForestClassifier(base_estimator=LinearRegression())
    >>> clf.fit(X, y)
    >>> clf.predict([[0, 0, 0, 0]])
    array([1])

    References
    ----------
    Regression-Enhanced Random Forests.
    Authors: Haozhe Zhang, Dan Nettleton, Zhengyuan Zhu.
    (https://arxiv.org/abs/1904.10416)
    """
    def __init__(self, base_estimator, *, n_estimators=100,
                 max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 min_weight_fraction_leaf=0., max_features="auto",
                 max_leaf_nodes=None, min_impurity_decrease=0.,
                 bootstrap=True, oob_score=False, n_jobs=None,
                 random_state=None, ccp_alpha=0.0, max_samples=None):

        self.base_estimator = base_estimator
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_features = max_features
        self.max_leaf_nodes = max_leaf_nodes
        self.min_impurity_decrease = min_impurity_decrease
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.ccp_alpha = ccp_alpha
        self.max_samples = max_samples

    def fit(self, X, y, sample_weight=None):
        """Build a Linear Forest from the training set (X, y).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The training input samples.

        y : array-like of shape (n_samples, ) or (n_samples, n_targets)
            Target values.

        sample_weight : array-like of shape (n_samples, ), default=None
            Sample weights.

        Returns
        -------
        self : object
        """
        # Convert data (X is required to be 2d and indexable)
        X, y = self._validate_data(
            X, y,
            reset=True,
            accept_sparse=True,
            dtype='float32',
            force_all_finite=True,
            ensure_2d=True,
            allow_nd=False,
            multi_output=False,
        )
        if sample_weight is not None:
            sample_weight = _check_sample_weight(sample_weight, X)

        self.classes_ = np.unique(y)
        if len(self.classes_) > 2:
            raise ValueError(
                "LinearForestClassifier supports only binary classification task. "
                "To solve a multi-lable classification task use "
                "LinearForestClassifier with OneVsRestClassifier from sklearn.")

        self._fit(X, y, sample_weight)

        return self

    def decision_function(self, X):
        """Predict confidence scores for samples.

        The confidence score for a sample is proportional to the signed
        distance of that sample to the hyperplane.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples.

        Returns
        -------
        pred : ndarray of shape (n_samples, )
            Confidence scores.
            Confidence score for self.classes_[1] where >0 means this
            class would be predicted.
        """
        check_is_fitted(self, attributes='base_estimator_')

        X = self._validate_data(
            X,
            reset=False,
            accept_sparse=True,
            dtype='float32',
            force_all_finite=True,
            ensure_2d=True,
            allow_nd=False,
            ensure_min_features=self.n_features_in_
        )

        linear_pred = self.base_estimator_.predict(X)
        forest_pred = self.forest_estimator_.predict(X)

        return linear_pred + forest_pred

    def predict(self, X):
        """Predict class for X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples.

        Returns
        -------
        pred : ndarray of shape (n_samples, )
            The predicted classes.
        """
        pred = self.decision_function(X)
        pred_class = (self._sigmoid(pred) > 0.5).astype(int)
        int_to_class = dict(enumerate(self.classes_))
        pred_class = np.array([int_to_class[i] for i in pred_class])

        return pred_class

    def predict_proba(self, X):
        """Predict class probabilities for X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples.

        Returns
        -------
        proba : ndarray of shape (n_samples, n_classes)
            The class probabilities of the input samples. The order of the
            classes corresponds to that in the attribute :term:`classes_`.
        """

        pred = self._sigmoid(self.decision_function(X))
        proba = np.zeros((X.shape[0], 2))
        proba[:, 0] = 1 - pred
        proba[:, 1] = pred

        return proba

    def predict_log_proba(self, X):
        """Predict class log-probabilities for X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples.

        Returns
        -------
        pred : ndarray of shape (n_samples, n_classes)
            The class log-probabilities of the input samples. The order of the
            classes corresponds to that in the attribute :term:`classes_`.
        """
        return np.log(self.predict_proba(X))


def _fit_sobolev_tree(estimator, X, y, sample_weight, n_samples, seed):
    rows = np.random.default_rng(seed).choice(
        len(X), size=n_samples, replace=False
    )

    tree = clone(estimator).set_params(random_state=seed)

    if hasattr(tree, "n_jobs"):
        tree.set_params(n_jobs=1)

    weights = None if sample_weight is None else sample_weight[rows]

    return tree.fit(X[rows], y[rows], sample_weight=weights), rows

class SobolevForestRegressor(RegressorMixin, BaseEstimator):

    def __init__(
        self,
        estimator,
        n_estimators=100,
        max_samples=0.7,
        n_jobs=-1,
        random_state=None,
    ):
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X)
        y = np.asarray(y)

        if sample_weight is not None:
            sample_weight = np.asarray(sample_weight)

        n_samples = (
            int(np.ceil(self.max_samples * len(X)))
            if isinstance(self.max_samples, float)
            else self.max_samples
        )

        self.estimator_seeds_ = np.random.default_rng(
            self.random_state
        ).integers(
            np.iinfo(np.int32).max,
            size=self.n_estimators,
        )

        fitted = Parallel(n_jobs=self.n_jobs)(
            delayed(_fit_sobolev_tree)(
                self.estimator,
                X,
                y,
                sample_weight,
                n_samples,
                seed,
            )
            for seed in self.estimator_seeds_
        )

        self.estimators_, self.estimators_samples_ = map(
            list,
            zip(*fitted),
        )

        return self

    def predict(self, X, alpha=None):
        check_is_fitted(self, "estimators_")

        prediction = self.estimators_[0].predict(X, alpha=alpha)
        for tree in self.estimators_[1:]:
            prediction += tree.predict(X, alpha=alpha)

        prediction /= len(self.estimators_)
        return prediction

class LocalSparseTreeRegressor(RegressorMixin, BaseEstimator):

    def __init__(self, *, local_degree=2, variant="A",
                 statistic="mean", threshold=0.2,
                 ridge=1.0, screen_ridge=None, max_aspect_ratio=4, gamma=0.0,
                 coarse_size=0.30, min_samples_leaf=0.025,
                 max_bins=25, max_features=None,
                 bounds=(-1., 1.), random_state=None):

        self.local_degree = local_degree
        self.variant = variant
        self.statistic = statistic
        self.threshold = threshold
        self.ridge = ridge
        self.screen_ridge = screen_ridge
        self.gamma = gamma
        self.max_aspect_ratio = max_aspect_ratio
        self.coarse_size = coarse_size
        self.min_samples_leaf = min_samples_leaf
        self.max_bins = max_bins
        self.max_features = max_features
        self.bounds = bounds
        self.random_state = random_state

    def _basis(self, d, m):
        if (d, m) not in self._bases:
            poly = PolynomialFeatures(m).fit(np.zeros((1, d)))
            powers = poly.powers_.T

            j, k = np.nonzero(powers)

            self._bases[d, m] = (
                poly,
                k.reshape(d, -1),
                powers[j, k].reshape(d, -1)
            )

        return self._bases[d, m]

    def _fit_cell(self, x, y, w, box, screen=False):
        d = x.shape[1]
        c = box.mean(0)
        r = (box[1] - box[0]) / 2

        if not d or self.local_degree == 0:
            beta = np.array([np.average(y, weights=w)])
            return (c, r, beta), np.zeros(d)

        m = self.local_degree

        if screen and self.variant == "C" and m == 3:
            m = 2

        poly, idx, power = self._basis(d, m)

        Z = poly.transform((x - c) / r)

        if (d, m) not in self._penalty:
            self._penalty[d, m] = self._ridge[:, poly.powers_.sum(axis=1)]

        lam = self._penalty[d, m][1 if screen else 0]

        if self.gamma and not screen:
            scale = r ** (-2 * self.gamma)
            lam = lam * poly.transform(scale[None, :])[0]

        positive = np.all(lam[1:] > 0)

        if (positive and not screen
                and len(lam) - 1 > len(y)
                and np.all(w == 1)):

            M = Z[:, 1:]
            mu = M.mean(axis=0)
            yc = y - y.mean()

            U = M - mu
            B = U / lam[1:]

            G = B @ U.T
            G.flat[::len(y) + 1] += 1

            b = B.T @ np.linalg.solve(G, yc)

            beta = np.r_[y.mean() - mu @ b, b]

        elif positive:
            ZW = Z.T * w
            G = ZW @ Z

            G.flat[::len(lam) + 1] += lam

            beta = np.linalg.solve(G, ZW @ y)

        else:
            sw = np.sqrt(w)

            beta = np.linalg.lstsq(
                np.vstack((sw[:, None] * Z, np.diag(np.sqrt(lam)))),
                np.r_[sw * y, np.zeros(len(lam))],
                rcond=None,
            )[0]

        score = None

        if screen:
            D = beta[idx] * power / r[:, None]
            G = Z[:, :D.shape[1]] @ D.T

            if self.statistic == "mean_square":
                G **= 2

            score = np.average(G, axis=0, weights=w)

        return (c, r, beta), score

    def fit(self, X, y, sample_weight=None):
        X, y = check_X_y(X, y, dtype=float, y_numeric=True)
        w = _check_sample_weight(sample_weight, X)
        n, p = X.shape

        n1, n2 = (
            ceil(n * v) if 0 < v < 1 else v
            for v in (self.coarse_size, self.min_samples_leaf)
        )

        lo, hi = self.bounds

        if (self.variant not in ("A", "B", "C")
                or self.statistic not in ("mean", "mean_square")):
            raise ValueError("Invalid variant or screening statistic.")

        if not 1 <= n2 <= n1 <= n or self.local_degree < 0:
            raise ValueError("Require 1 <= N2 <= N1 <= n and degree >= 0.")

        if lo >= hi or X.min() < lo or X.max() > hi:
            raise ValueError("Training data must lie inside bounds.")

        self._ridge = np.zeros((2, self.local_degree + 1))
        self._ridge[:, 1:] = self.ridge

        if self.screen_ridge is not None:
            self._ridge[1, 1:] = self.screen_ridge

        self._penalty = {}

        if not np.isfinite(self._ridge).all() or (self._ridge < 0).any():
            raise ValueError("Invalid ridge penalties.")

        if min(self.threshold, w.min()) < 0 or w.sum() == 0:
            raise ValueError("Invalid threshold or weights.")

        if self.max_aspect_ratio is not None and self.max_aspect_ratio < 2:
            raise ValueError("Use an aspect ratio >= 2 or None.")

        if self.max_bins < 2 or (
            self.max_features is not None and self.max_features < 1
        ):
            raise ValueError("Invalid bin or feature count.")

        self.n_features_in_ = p
        self.leaves_, self.screens_, self._bases = {}, {}, {}

        rng = np.random.default_rng(self.random_state)
        probs = np.linspace(0, 1, self.max_bins)[1:-1]

        root = np.repeat(
            np.array(self.bounds, dtype=float)[:, None], p, axis=1
        )

        screen_at = {
            "A": "coarse",
            "B": "fine",
            "C": "screen",
        }[self.variant]

        # Path, observation indices, active coordinates, bounds, stage
        stack = [((), np.arange(n), np.arange(p), root, "coarse")]

        while stack:
            path, rows, S, box, stage = stack.pop()

            x = X[np.ix_(rows, S)]
            y0, w0 = y[rows], w[rows]
            fit = None

            # Screening
            if stage == screen_at:
                fit, score = self._fit_cell(
                    x, y0, w0, box, screen=True
                )

                self.screens_[path] = S, score
                keep = np.abs(score) >= self.threshold

                if not keep.all():
                    S = S[keep]
                    x = x[:, keep]
                    box = box[:, keep]
                    fit = None

                # Variant C screens exactly once
                if stage == "screen":
                    stage = "fine"
                    fit = None

            # CART
            j = None

            if S.size and len(rows) >= 2 * n2:
                features = np.arange(S.size)

                if self.max_features is not None and self.max_features < S.size:
                    features = rng.choice(
                        S.size, self.max_features, replace=False
                    )

                t, j = _fast_cart_cut(
                    x,
                    np.argsort(x, axis=0),
                    features,
                    w0,
                    w0 * (y0 - np.average(y0, weights=w0)),
                    w0.sum(),
                    box,
                    probs,
                    n2,
                    self.max_aspect_ratio or np.inf,
                )

                if j == -1:
                    j = None

            if j is None:
                # Coarse CART exhausted before crossing N1
                if self.variant == "C" and stage == "coarse":
                    stack.append((path, rows, S, box, "screen"))
                    continue

                # Terminal polynomial estimation
                if fit is None:
                    fit, _ = self._fit_cell(x, y0, w0, box)

                self.leaves_[path] = (S, *fit)
                continue

            # Stage transition
            left = x[:, j] <= t
            nl = left.sum()

            if stage == "coarse" and min(nl, len(rows) - nl) < n1:
                stage = "screen" if self.variant == "C" else "fine"

            for side, mask, edge in (("L", left, 1), ("R", ~left, 0)):
                child = box.copy()
                child[edge, j] = t

                key = path + ((S[j], side, t),)
                stack.append((key, rows[mask], S, child, stage))

        return self

    def predict(self, X, alpha=None):
        check_is_fitted(self, "leaves_")
        X = check_array(X, dtype=float)

        p = self.n_features_in_
        alpha = np.zeros(p, dtype=int) if alpha is None else np.asarray(alpha)

        if (X.shape[1] != p or alpha.shape != (p,)
                or (alpha < 0).any() or (alpha % 1).any()):
            raise ValueError("Check the feature count and derivative multi-index.")

        out = np.zeros(len(X))
        order = alpha.sum()

        if order > self.local_degree:
            return out

        alpha = alpha.astype(np.intp, copy=False)

        for mask, (S, c, r, beta) in _leaf_rows(self, X):

            # Derivatives involving eliminated coordinates are zero
            if alpha[S].sum() != order:
                continue

            m = self.local_degree

            # Differentiate polynomial coefficients
            for j in np.repeat(np.arange(S.size), alpha[S]):
                _, idx, power = self._basis(S.size, m)

                beta = beta[idx[j]] * power[j] / r[j]
                m -= 1

            # Evaluate the resulting polynomial
            if not S.size or m == 0:
                out[mask] = beta[0]
            else:
                z = (X[np.ix_(mask, S)] - c) / r
                poly, _, _ = self._basis(S.size, m)

                out[mask] = poly.transform(z) @ beta

        return out

class LocalSparseForestRegressor(SobolevForestRegressor):

    def support_frequency(self, X):
        check_is_fitted(self, "estimators_")
        X = check_array(X, dtype=float)

        if X.shape[1] != self.estimators_[0].n_features_in_:
            raise ValueError("Wrong number of features.")

        freq = np.zeros(X.shape)

        for tree in self.estimators_:
            for path, (S, *_) in tree.leaves_.items():
                freq[np.ix_(_predict_branch(X, path), S)] += 1

        return freq / len(self.estimators_)

from numba import njit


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
    splits = {
        path[:i]: (j, t)
        for path in tree.leaves_
        for i, (j, _, t) in enumerate(path)
    }

    stack = [((), np.arange(len(X)))]

    while stack:
        path, rows = stack.pop()

        if path in tree.leaves_:
            yield rows, tree.leaves_[path]
            continue

        j, t = splits[path]
        left = X[rows, j] <= t

        if left.any():
            stack.append((
                path + ((j, "L", t),), rows[left]
            ))

        if not left.all():
            stack.append((
                path + ((j, "R", t),), rows[~left]
            ))