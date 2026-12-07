"""Energy-normalized, source-fitted joint ridge for frozen feature blocks."""
from dataclasses import dataclass

import numpy as np


def flatten(block):
    x = np.asarray(block, dtype=np.float64)
    if x.ndim < 2 or x.size == 0 or not np.isfinite(x).all():
        raise ValueError("Expected a non-empty, finite [trials, ...] feature block")
    return x.reshape(len(x), -1)


@dataclass(frozen=True)
class JointRidge:
    bias: np.ndarray
    blocks: tuple

    @classmethod
    def fit(cls, blocks, labels, weights, alpha=1.0):
        """Fit using only earlier-session features and labels."""
        labels = np.asarray(labels)
        if labels.ndim != 1 or labels.dtype.kind not in "iu":
            raise ValueError("Labels must be a vector of integer class IDs")
        classes = np.unique(labels)
        if len(classes) not in (2, 4) or not np.array_equal(classes, np.arange(len(classes))):
            raise ValueError("Calibration must contain all contiguous class IDs (2 or 4 classes)")
        weights = np.asarray(weights, dtype=np.float64)
        if (not blocks or weights.shape != (len(blocks),) or not np.isfinite(weights).all()
                or np.any(weights <= 0) or not np.isclose(weights.sum(), 1)
                or not np.isfinite(alpha) or alpha <= 0):
            raise ValueError("Use positive weights summing to one and positive ridge regularization")

        target = np.eye(len(classes))[labels]
        bias = target.mean(axis=0)
        gram = np.zeros((len(labels), len(labels)), dtype=np.float64)
        fit_parts = []
        for block, weight in zip(blocks, weights, strict=True):
            x = flatten(block)
            if len(x) != len(labels):
                raise ValueError("Feature and label row counts differ")
            mean = x.mean(axis=0)
            scale = np.maximum(x.std(axis=0, ddof=0), 1e-4)
            x = (x - mean) / scale
            energy = max(float(np.square(x).sum(axis=1).mean()), 1e-12)
            factor = weight / energy
            gram += factor * (x @ x.T)
            fit_parts.append((mean, scale, x, factor))
        system = (gram + gram.T) / 2 + alpha * np.eye(len(labels))
        dual = np.linalg.solve(system, target - bias)
        if not np.isfinite(dual).all() or np.max(np.abs(system @ dual - (target - bias))) > 1e-9:
            raise ArithmeticError("Ridge system did not satisfy the solve residual check")
        return cls(bias, tuple((mean, scale, factor * (x.T @ dual))
                               for mean, scale, x, factor in fit_parts))

    def scores(self, blocks):
        """Apply saved source-fold scaling and coefficients to query trials."""
        if len(blocks) != len(self.blocks):
            raise ValueError("Feature block count changed between fit and query")
        scores = None
        for block, (mean, scale, coefficient) in zip(blocks, self.blocks, strict=True):
            x = flatten(block)
            if x.shape[1:] != mean.shape or (scores is not None and len(x) != len(scores)):
                raise ValueError("Query feature dimensions do not match the fitted layout")
            prediction = ((x - mean) / scale) @ coefficient
            scores = prediction if scores is None else scores + prediction
        return scores + self.bias


def probabilities(scores):
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)
