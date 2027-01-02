import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from naive_bayes import MultinomialNaiveBayes


class TestNaiveBayes(unittest.TestCase):
    def test_hand_calculation(self):
        model = MultinomialNaiveBayes().fit([[2, 0], [0, 1]], [1, 0])
        np.testing.assert_allclose(np.exp(model.feature_log_prob_),
                                   [[1/3, 2/3], [3/4, 1/4]])
        np.testing.assert_allclose(model.predict_proba([[1, 0]]), [[4/13, 9/13]])
        np.testing.assert_array_equal(model.predict([[1, 0], [0, 1]]), [1, 0])

    def test_empty_document_uses_priors(self):
        model = MultinomialNaiveBayes().fit([[1], [0], [1]], ["b", "a", "b"])
        np.testing.assert_allclose(model.predict_proba([[0]]), [[1/3, 2/3]])
        self.assertEqual(model.predict([[0]])[0], "b")

    def test_fractional_weights_and_long_messages(self):
        model = MultinomialNaiveBayes(alpha=0.5).fit([[0.5, 0], [0, 0.5]], [0, 1])
        probs = model.predict_proba([[1, 0], [10000, 10000]])
        np.testing.assert_allclose(probs, [[2/3, 1/3], [0.5, 0.5]])
        self.assertEqual(model.predict([[0, 0]])[0], 0)

    def test_refit_replaces_previous_classes(self):
        model = MultinomialNaiveBayes().fit(np.eye(3), [2, 4, 6])
        np.testing.assert_array_equal(model.predict(np.eye(3)), [2, 4, 6])
        model.fit([[1]], [9])
        np.testing.assert_array_equal(model.predict([[0]]), [9])

    def test_invalid_inputs(self):
        for alpha in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                MultinomialNaiveBayes(alpha)
        model = MultinomialNaiveBayes()
        with self.assertRaises(RuntimeError):
            model.predict([[1]])
        for X in ([1], [[]], [[-1]], [[np.inf]], [[np.nan]], [[1], [2]]):
            with self.assertRaises(ValueError):
                model.fit(X, [1])
        with self.assertRaises(ValueError):
            model.fit([[1]], [1]).predict([[1, 2]])
