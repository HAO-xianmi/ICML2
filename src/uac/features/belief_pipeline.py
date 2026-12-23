"""Prompt-grouped nested cross-fitting and frozen prefix beliefs."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from uac.data.trace_io import validate_checkpoints
from uac.math_core.belief_volatility import (
    estimate_markov_parameters,
    fit_state_conditional_blending,
)

from .prefix_features import FEATURE_NAMES


def _prefix_arrays(features, done_mask):
    x, done = np.asarray(features, dtype=float), np.asarray(done_mask)
    if (x.ndim != 3 or 0 in x.shape or x.shape[-1] != len(FEATURE_NAMES)
            or not np.isfinite(x).all() or done.shape != x.shape[:2]
            or done.dtype != bool or np.any(done[:, :-1] & ~done[:, 1:])):
        raise ValueError("Require finite (N, K, 11) features and absorbing boolean (N, K) done_mask")
    return x, done


def _outcomes(y, n):
    y = np.asarray(y, dtype=float)
    if y.shape != (n,) or not np.all((y == 0) | (y == 1)):
        raise ValueError("Require one binary outcome per trace")
    return y


class PrefixStateDiscretizer:
    """Checkpoint-specific training quantiles of a dimensionless prefix score."""

    def __init__(self, n_active_states=4):
        if type(n_active_states) is not int or n_active_states < 1:
            raise ValueError("n_active_states must be a positive integer")
        self.n_active_states = n_active_states
        self.done_state_id = n_active_states
        self.n_states = n_active_states + 1
        self.edges_ = None

    @staticmethod
    def _score(x):
        return (np.log1p(np.maximum(0, x[..., 6])) + x[..., 5]
                - (x[..., 0] + x[..., 1]) / 2 - np.log1p(np.maximum(0, x[..., 2])))

    def fit(self, features, done_mask):
        x, done = _prefix_arrays(features, done_mask)
        score = self._score(x)
        quantiles = np.arange(1, self.n_active_states) / self.n_active_states
        self.edges_ = tuple(
            np.unique(np.quantile(col[~dead], quantiles)) if not dead.all() else np.array([])
            for col, dead in zip(score.T, done.T)
        )
        return self

    def transform(self, features, done_mask):
        x, done = _prefix_arrays(features, done_mask)
        if self.edges_ is None or len(self.edges_) != x.shape[1]:
            raise ValueError("Fit the discretizer on the same checkpoint grid before predicting")
        states = np.column_stack([
            np.searchsorted(edges, column, side="right")
            for edges, column in zip(self.edges_, self._score(x).T)
        ])
        states[done] = self.done_state_id
        return states


@dataclass(frozen=True)
class FoldCalibration:
    train_indices: np.ndarray
    test_indices: np.ndarray
    training_beliefs: np.ndarray
    training_states: np.ndarray
    markov_params: tuple[np.ndarray, np.ndarray, np.ndarray]
    gamma_seq: np.ndarray


@dataclass(frozen=True)
class BeliefResult:
    m_seq: np.ndarray
    states_seq: np.ndarray
    done_mask: np.ndarray
    done_state_id: int
    n_states: int
    markov_params: tuple[np.ndarray, np.ndarray, np.ndarray]
    interval_costs: np.ndarray | None
    gamma_seq: np.ndarray
    fold_ids: np.ndarray | None = None
    folds: tuple[FoldCalibration, ...] = ()


class PrefixBeliefPipeline:
    """Fit each held-out fold using only training prompt features and labels."""

    def __init__(self, n_active_states=4, n_folds=5, classifier="logistic", random_state=42):
        if classifier not in {"logistic", "hgb"}:
            raise ValueError("classifier must be 'logistic' or 'hgb'")
        if type(n_folds) is not int or n_folds < 2:
            raise ValueError("n_folds must be an integer >= 2")
        self.discretizer_ = PrefixStateDiscretizer(n_active_states)
        self.n_folds = n_folds
        self.classifier = classifier
        self.random_state = random_state
        self.classifiers_ = None

    def _fold_ids(self, prompt_ids):
        groups, inverse = np.unique(prompt_ids, return_inverse=True)
        order = np.random.default_rng(self.random_state).permutation(len(groups))
        fold_for_group = np.empty(len(groups), dtype=int)
        fold_for_group[order] = np.arange(len(groups)) % min(self.n_folds, len(groups))
        return fold_for_group[inverse]

    def _classifiers(self, x, done, y):
        models = []
        for k in range(x.shape[1]):
            rows = ~done[:, k]
            labels = y[rows]
            if labels.size == 0 or labels.min() == labels.max():
                models.append(float(labels.mean() if labels.size else y.mean()))
                continue
            if self.classifier == "logistic":
                model = make_pipeline(StandardScaler(), LogisticRegression(random_state=self.random_state))
            else:
                model = HistGradientBoostingClassifier(
                    max_iter=40, min_samples_leaf=10, random_state=self.random_state,
                )
            models.append(model.fit(x[rows, k], labels))
        return tuple(models)

    @staticmethod
    def _raw(models, x, done):
        eta = np.full(done.shape, 0.5)
        for k, model in enumerate(models):
            rows = ~done[:, k]
            if rows.any():
                eta[rows, k] = model if isinstance(model, float) else model.predict_proba(x[rows, k])[:, 1]
        return eta

    def _nested(self, eta, done, states, y, gamma=None):
        fit = gamma is None
        n_states = self.discretizer_.n_states
        if fit:
            gamma = np.zeros((eta.shape[1] - 1, n_states))
        m = eta.copy()
        for k in range(m.shape[1]):
            if k:
                if fit:
                    active = ~done[:, k]
                    gamma[k - 1] = fit_state_conditional_blending(
                        y[active], m[active, k - 1], eta[active, k], states[active, k - 1], n_states,
                    )
                w = gamma[k - 1, states[:, k - 1]]
                m[:, k] = (1 - w) * m[:, k - 1] + w * eta[:, k]
            if y is not None:
                m[done[:, k], k] = y[done[:, k]]
        if y is None:
            m[done] = np.nan
        return m, gamma

    def _markov(self, states, y, m, costs):
        return estimate_markov_parameters(
            states, y, m, costs, self.discretizer_.n_states,
            done_state_id=self.discretizer_.done_state_id,
        )

    def fit_predict_oof(self, features, done_mask, y, prompt_ids, interval_costs, checkpoints):
        """Use inner OOF training predictions for blending and outer OOF for replay."""
        x, done = _prefix_arrays(features, done_mask)
        y = _outcomes(y, len(x))
        validate_checkpoints(checkpoints)
        ids, costs = np.asarray(prompt_ids), np.asarray(interval_costs, dtype=float)
        if (ids.shape != (len(x),) or ids.dtype.kind != "U" or np.any(ids == "")
                or len(np.unique(ids)) < 2):
            raise ValueError("Grouped cross-fitting requires at least two distinct string prompt IDs")
        if (costs.shape != done.shape or not np.isfinite(costs).all() or np.any(costs < 0)
                or np.any(costs[done] != 0) or len(checkpoints) != x.shape[1]):
            raise ValueError("interval_costs must align with checkpoints and be zero after natural termination")
        fold_ids = self._fold_ids(ids)
        outer_raw = np.empty(done.shape)
        m = np.empty(done.shape)
        states = np.empty(done.shape, dtype=int)
        folds = []
        with threadpool_limits(limits=1):
            for fold in np.unique(fold_ids):
                train = np.flatnonzero(fold_ids != fold)
                test = np.flatnonzero(fold_ids == fold)
                xt, dt, yt = x[train], done[train], y[train]
                discretizer = PrefixStateDiscretizer(self.discretizer_.n_active_states).fit(xt, dt)
                training_states = discretizer.transform(xt, dt)
                inner_ids = self._fold_ids(ids[train])
                inner_raw = np.full(dt.shape, 0.5)
                if np.unique(inner_ids).size > 1:
                    for inner in np.unique(inner_ids):
                        use = inner_ids != inner
                        models = self._classifiers(xt[use], dt[use], yt[use])
                        inner_raw[~use] = self._raw(models, xt[~use], dt[~use])
                training_m, gamma = self._nested(inner_raw, dt, training_states, yt)
                states[test] = discretizer.transform(x[test], done[test])
                models = self._classifiers(xt, dt, yt)
                outer_raw[test] = self._raw(models, x[test], done[test])
                m[test], _ = self._nested(outer_raw[test], done[test], states[test], y[test], gamma)
                parameters = self._markov(training_states, yt, training_m, costs[train])
                folds.append(FoldCalibration(train, test, training_m, training_states, parameters, gamma))
            self.discretizer_.fit(x, done)
            frozen_states = self.discretizer_.transform(x, done)
            frozen_m, self.gamma_seq_ = self._nested(outer_raw, done, frozen_states, y)
            self.classifiers_ = self._classifiers(x, done, y)
        self.markov_params_ = self._markov(frozen_states, y, frozen_m, costs)
        return BeliefResult(
            m, states, done, self.discretizer_.done_state_id, self.discretizer_.n_states,
            self._markov(states, y, m, costs), costs, self.gamma_seq_, fold_ids, tuple(folds),
        )

    def predict_frozen(self, features, done_mask, y=None):
        """Apply frozen source artifacts. Terminal beliefs are NaN if ungraded."""
        if self.classifiers_ is None:
            raise ValueError("Fit the source belief pipeline before frozen prediction")
        x, done = _prefix_arrays(features, done_mask)
        y = None if y is None else _outcomes(y, len(x))
        states = self.discretizer_.transform(x, done)
        with threadpool_limits(limits=1):
            m, gamma = self._nested(self._raw(self.classifiers_, x, done), done, states, y, self.gamma_seq_)
        return BeliefResult(
            m, states, done, self.discretizer_.done_state_id, self.discretizer_.n_states,
            self.markov_params_, None, gamma,
        )
