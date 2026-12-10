"""Checks for temporal context, categorical encoding and TimeSHAP attributions."""

import unittest

import numpy as np
import torch

from machine_learning.src.preprocessor import Preprocessor
from machine_learning_rl_training.src.drqn import RecurrentQNetwork
from main_explain_drqn_timeshap import FEATURES, SequenceScore, explain_history, reference_event


class TimeSHAPTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.categories = np.array([
            [1, 0, 0, 0, 0, 0, 1], [2, 1, 1, 1, 1, 1, 2], [1, 0, 2, 0, 0, 0, 3],
            [2, 1, 3, 1, 1, 1, 1], [1, 0, 4, 0, 0, 0, 2],
        ], dtype=float)
        preprocessor = Preprocessor(feature_types=['cat'] * 7, bins_buck=[])
        preprocessor.fit(self.categories)
        self.network = RecurrentQNetwork(4 + preprocessor.no_transf_cols, 3, (8, 8), 6).eval()
        self.score = SequenceScore(self.network, preprocessor, action=1, batch_size=2)
        numeric = np.random.default_rng(7).random((5, 4))
        self.sequence = np.concatenate([numeric, self.categories], axis=1)

    def test_round_trip_and_grouped_categories(self):
        encoded = self.score.encode(self.sequence)
        np.testing.assert_allclose(self.score.decode(encoded), self.sequence, atol=1e-7)
        reference = reference_event([self.sequence])
        mixed = self.sequence.copy()
        mixed[:, [4, 6, 10]] = reference[:, [4, 6, 10]]
        encoded = self.score.encode(mixed)
        offset = 4
        for column in range(7):
            count = self.score.preprocessor.col_info[column]['no_classes']
            group = encoded[:, offset:offset + count]
            np.testing.assert_array_equal(group.sum(axis=1), np.ones(5))
            self.assertTrue(np.isin(group, [0, 1]).all())
            offset += count

    def test_full_history_matches_streaming_and_has_no_cross_call_state(self):
        encoded = self.score.encode(self.sequence)
        hidden = None
        with torch.inference_mode():
            for observation in encoded:
                values, hidden = self.network(torch.from_numpy(observation), hidden)
        expected = float(values[1])
        original_weights = {key: value.clone() for key, value in self.network.state_dict().items()}
        batch = np.stack([self.sequence, self.sequence[::-1].copy(), self.sequence])
        result = self.score(batch)
        self.assertEqual(result.shape, (3, 1))
        np.testing.assert_allclose(result[[0, 2], 0], expected, atol=1e-6)
        self.score(batch[:, :1])
        np.testing.assert_allclose(self.score(self.sequence[None])[0, 0], expected, atol=1e-6)
        for key, value in self.network.state_dict().items():
            torch.testing.assert_close(value, original_weights[key], rtol=0, atol=0)

    def test_known_attributions_and_lap_order(self):
        # A known additive sequence model verifies both contribution values and event alignment.
        def score(sequences):
            return (2 * sequences[:, :, 0].sum(axis=1) + 3 * sequences[:, -1, 1])[:, None]

        sequence = np.zeros((3, len(FEATURES)))
        sequence[:, 0] = [1, 2, 3]
        sequence[:, 1] = [5, 7, 11]
        events, features, checks = explain_history(
            score, sequence, np.zeros((1, len(FEATURES))), np.array([10, 11, 12]), 256, 7)
        np.testing.assert_array_equal(events['Tour'], [10, 11, 12])
        np.testing.assert_allclose(events['Shapley Value'], [2, 4, 39], atol=1e-5)
        by_feature = features.set_index('Feature')['Shapley Value']
        self.assertAlmostEqual(by_feature[FEATURES[0]], 12, places=5)
        self.assertAlmostEqual(by_feature[FEATURES[1]], 33, places=5)
        self.assertAlmostEqual(checks['difference'], 45)
        self.assertAlmostEqual(checks['event_additivity_residual'], 0, places=5)
        self.assertAlmostEqual(checks['feature_additivity_residual'], 0, places=5)


if __name__ == '__main__':
    unittest.main()
