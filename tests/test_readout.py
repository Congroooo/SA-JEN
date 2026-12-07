import unittest

import numpy as np

from evaluate import evaluate, synthetic
from sajen.adaptation import SessionRisk, subject_objective
from sajen.readout import JointRidge


class ReadoutTest(unittest.TestCase):
    def test_against_weighted_kernel_scores(self):
        rng = np.random.default_rng(12)
        for count in (2, 4):
            y = np.tile(np.arange(count), 5)
            x = [rng.normal(size=(len(y), 7)), rng.normal(size=(len(y), 12))]
            q = [rng.normal(size=(6, v.shape[1])) for v in x]
            for weights in ((1.0,), (0.5, 0.5), (0.25, 0.75)):
                rows = []
                for a, b, w in zip(x, q, weights):
                    mu, sd = a.mean(0), np.maximum(a.std(0), 1e-4)
                    scale = np.sqrt(w / np.maximum(np.square((a-mu)/sd).sum(1).mean(), 1e-12))
                    rows.append(((a-mu)/sd*scale, (b-mu)/sd*scale))
                fit, query = (np.concatenate(columns, axis=1) for columns in zip(*rows))
                target = np.eye(count)[y]
                bias = target.mean(0)
                expect = query @ fit.T @ np.linalg.solve(fit @ fit.T + np.eye(len(fit)), target-bias) + bias
                actual = JointRidge.fit(x[:len(weights)], y, weights).scores(q[:len(weights)])
                np.testing.assert_allclose(actual, expect, atol=1e-12, rtol=0)

    def test_query_labels_do_not_affect_predictions(self):
        fold = synthetic()
        first, _ = evaluate([fold], 0.75)
        changed, _ = evaluate([{**fold, "query_y": (fold["query_y"] + 1) % 4}], 0.75)
        for arm in first:
            np.testing.assert_array_equal(first[arm], changed[arm])

    def test_fold_alignment(self):
        fold = synthetic()
        pair = {**fold, "query_id": np.arange(len(fold["query_y"]))}
        once, _ = evaluate([pair], 0.75)
        twice, _ = evaluate([pair, pair], 0.75)
        for arm in once:
            np.testing.assert_array_equal(once[arm], twice[arm])
        with self.assertRaises(ValueError):
            evaluate([pair, {**pair, "query_id": pair["query_id"][::-1]}], 0.75)

    def test_dro_reweights_only_after_update(self):
        risk = SessionRisk()
        key = ("Lee2019", 1)
        before = subject_objective(risk, key, {1: 1.0, 2: 3.0}, {1: 2.0, 2: 4.0})
        self.assertAlmostEqual(before, 2.3)
        risk.update(key, {1: 1.0, 2: 3.0})
        weights = risk.weights(key, (1, 2))
        self.assertGreater(weights[2], 0.5)
        self.assertAlmostEqual(sum(weights.values()), 1.0)
        self.assertEqual(risk.weights(("Lee2019", 2), (1, 2)), {1: 0.5, 2: 0.5})


if __name__ == "__main__":
    unittest.main()
