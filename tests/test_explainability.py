"""Small deterministic regressions for attribution and tree explanations."""
import unittest

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from explainability.attribution import FEATURES, explain_history
from explainability.counterfactual import closest, leaf_boxes
from explainability.viper import decision_path


class ExplanationsTest(unittest.TestCase):
    def test_exact_attributions_and_event_order(self):
        def score(sequences):
            return (2 * sequences[:, :, 0].sum(axis=1) + 3 * sequences[:, -1, 1])[:, None]

        seq = np.zeros((3, len(FEATURES)))
        seq[:, 0], seq[:, 1] = [1, 2, 3], [5, 7, 11]
        events, features, _ = explain_history(score, seq, seq[:1] * 0, np.arange(10, 13), 256, 7)
        np.testing.assert_allclose(events['Shapley Value'], [2, 4, 39], atol=1e-6)
        np.testing.assert_allclose(features.set_index('Feature').loc[FEATURES[:2], 'Shapley Value'], [12, 33])

    def test_nearest_target_agrees_with_exhaustive_search(self):
        data = np.zeros((9, len(FEATURES)))
        data[:, 0] = np.repeat([0.25, 0.5, 0.75], 3)
        data[:, 4] = np.tile([1, 2, 3], 3)
        labels = (data[:, 0] > 0.5) | (data[:, 4] == 3)
        tree = DecisionTreeClassifier(random_state=0).fit(data, labels.astype(int))
        grids = [np.unique(data[:, j]) for j in range(data.shape[1])]
        for state, label in zip(data, labels):
            alternative = int(not label)
            result = closest(tree, list(leaf_boxes(tree)), state, alternative, grids)
            feasible = data[labels != label]
            costs = abs(feasible[:, 0] - state[0]) + (feasible[:, 4] != state[4])
            self.assertAlmostEqual(result['distance'], costs.min())
            self.assertEqual(tree.predict([result['state']])[0], alternative)
            self.assertTrue(decision_path(tree, state))
        self.assertIsNone(closest(tree, list(leaf_boxes(tree)), data[0], 5, grids))

    def test_driver_is_immutable(self):
        data = np.zeros((2, len(FEATURES)))
        data[:, -1] = [1, 2]
        tree = DecisionTreeClassifier().fit(data, [0, 1])
        grids = [np.unique(data[:, j]) for j in range(data.shape[1])]
        self.assertIsNone(closest(tree, list(leaf_boxes(tree)), data[0], 1, grids))


if __name__ == '__main__':
    unittest.main()
