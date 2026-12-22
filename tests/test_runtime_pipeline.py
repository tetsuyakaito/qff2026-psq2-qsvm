"""Small, genuine runtime regressions for the Phase 2 workflow.

These tests exercise the production functions on synthetic inputs without
touching the organizer dataset or the submitted outputs.
"""
from __future__ import annotations

import unittest

import numpy as np
from numpy.testing import assert_allclose
from sklearn.preprocessing import StandardScaler

import q2_solution as model


class RuntimePipelineTests(unittest.TestCase):
    def test_fold_preprocessing_is_independent_of_validation(self) -> None:
        rng = np.random.default_rng(42)
        x_train = rng.normal(size=(20, model.N_INPUT_FEATURES))
        x_validation = rng.normal(size=(4, model.N_INPUT_FEATURES))

        first = model._fit_fold_preprocessing(x_train, x_validation)
        shifted = model._fit_fold_preprocessing(x_train, x_validation + 100.0)
        train_reduced, other_reduced, train_scaled, other_scaled, pca = first

        # Perturb validation heavily: training transforms must not change.
        assert_allclose(train_reduced, shifted[0], atol=1e-10)
        assert_allclose(train_scaled, shifted[2], atol=1e-10)
        assert_allclose(pca.components_, shifted[4].components_, atol=1e-10)
        self.assertFalse(np.allclose(other_scaled, shifted[3]))

        # Independently check scaler behavior and PCA transformation.
        scaler = StandardScaler().fit(x_train)
        assert_allclose(train_scaled, scaler.transform(x_train), atol=1e-10)
        assert_allclose(other_scaled, scaler.transform(x_validation), atol=1e-10)
        assert_allclose(other_reduced, pca.transform(other_scaled), atol=1e-10)
        self.assertEqual(train_reduced.shape, (20, model.N_PCA_FEATURES))
        self.assertEqual(other_reduced.shape, (4, model.N_PCA_FEATURES))

    def test_stratified_folds_have_no_train_validation_overlap(self) -> None:
        x = np.zeros((20, model.N_INPUT_FEATURES))
        y = np.tile([0, 1], 10)
        seen = []
        for train, validation in model._stratified_folds(x, y):
            self.assertFalse(set(train) & set(validation))
            self.assertEqual(len(train) + len(validation), len(x))
            self.assertEqual(set(y[validation]), {0, 1})
            seen.extend(validation)
        self.assertEqual(sorted(seen), list(range(len(x))))

    def test_simulated_kernels_and_small_svm_fit(self) -> None:
        rng = np.random.default_rng(13)
        training = rng.normal(size=(4, model.N_QUBITS))
        # An identical feature row must produce unit normalized overlap.
        validation = np.vstack((training[0], rng.normal(size=model.N_QUBITS)))
        combined = np.vstack((training, validation))
        labels = np.array([0, 1, 0, 1])
        n = 2 ** model.N_QUBITS

        for noisy in (False, True):
            with self.subTest(noisy=noisy):
                states = model._simulate_states(combined, noisy=noisy)
                self.assertTrue(np.isfinite(states).all())
                if noisy:
                    self.assertEqual(states.shape, (6, n, n))
                    assert_allclose(np.trace(states, axis1=1, axis2=2), 1.0,
                                    atol=1e-8)
                    assert_allclose(states, states.conj().swapaxes(1, 2),
                                    atol=1e-8)
                else:
                    self.assertEqual(states.shape, (6, n))
                    assert_allclose(np.sum(np.abs(states) ** 2, axis=1), 1.0,
                                    atol=1e-8)

                # Check the underlying self-overlap before the production code
                # forces the training diagonal to one.
                raw = model._kernel_between(states, states, noisy=noisy)
                assert_allclose(np.diag(raw), 1.0, atol=1e-8)
                gram, query = model._training_and_validation_kernels(
                    states, len(training), noisy=noisy
                )
                self.assertEqual(gram.shape, (4, 4))
                self.assertEqual(query.shape, (2, 4))
                assert_allclose(gram, gram.T, atol=1e-8)
                self.assertTrue(np.isfinite(gram).all())
                self.assertTrue(np.isfinite(query).all())
                self.assertGreaterEqual(np.min(gram), 0.0)
                self.assertLessEqual(np.max(gram), 1.0)
                self.assertGreaterEqual(np.min(query), 0.0)
                self.assertLessEqual(np.max(query), 1.0)
                # This is a numerical regression on a tiny Gram matrix, not a
                # proof of positive semidefiniteness for every possible input.
                self.assertGreaterEqual(np.linalg.eigvalsh(gram).min(), -1e-8)
                assert_allclose(query[0], gram[0], atol=1e-8)
                pred, _ = model._precomputed_predictions(
                    gram, query, labels, c_value=1.0
                )
                self.assertEqual(pred.shape, (2,))
                self.assertTrue(set(pred).issubset({0, 1}))


if __name__ == "__main__":
    unittest.main()
