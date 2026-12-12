"""TimeSHAP on decoded race histories with a fixed action score."""

import numpy as np
import torch

FEATURES = [
    'Avancement course', 'Position relative', 'Perte de positions estimée', 'Âge relatif des pneus',
    'Composé', 'Deux composés utilisés', 'Statut SC/VSC', 'Voiture proche devant',
    'Voiture proche derrière', 'Undercut défendable', 'Pilote',
]


class SequenceScore:
    """TimeSHAP interface: (batch, time, 11 semantic features) -> (batch, 1).

    One-hot categories are decoded before explanation and re-encoded here. A
    category is therefore perturbed as a whole, not bit by bit. Each call rebuilds
    the LSTM state from the start of each sequence, with no state shared across calls.
    """

    def __init__(self, network, preprocessor, action, batch_size=64):
        if not 0 <= action < network.no_actions:
            raise ValueError('Action incompatible avec le modèle.')
        self.network = network.eval()
        self.preprocessor = preprocessor
        self.action = action
        self.batch_size = batch_size

    def decode(self, encoded):
        shape = encoded.shape[:-1]
        flat = encoded.reshape(-1, encoded.shape[-1])
        categories = self.preprocessor.reverse(flat[:, 4:])
        return np.concatenate([flat[:, :4], categories], axis=1).reshape(*shape, len(FEATURES))

    def encode(self, semantic):
        shape = semantic.shape[:-1]
        flat = semantic.reshape(-1, len(FEATURES))
        categories = self.preprocessor.transform(flat[:, 4:], dtype_out=np.float32)
        return np.concatenate([flat[:, :4], categories], axis=1).astype(np.float32).reshape(
            *shape, self.network.observation_size)

    def __call__(self, sequences):
        sequences = np.asarray(sequences)
        if sequences.ndim != 3 or sequences.shape[1] == 0 or sequences.shape[2] != len(FEATURES):
            raise ValueError('Séquences attendues : (nombre, tours, 11 variables).')
        scores = []
        with torch.inference_mode():
            for start in range(0, len(sequences), self.batch_size):
                encoded = self.encode(sequences[start:start + self.batch_size])
                q_values, _ = self.network(torch.from_numpy(encoded), hidden=None)
                scores.append(q_values[:, -1, self.action].numpy())
        return np.concatenate(scores)[:, None]


def reference_event(histories):
    """Median of numeric features; mode of each category (never fractional one-hot)."""
    observations = np.concatenate(histories, axis=0)
    reference = np.median(observations, axis=0)
    for column in range(4, len(FEATURES)):
        values, counts = np.unique(observations[:, column], return_counts=True)
        reference[column] = values[counts.argmax()]
    return reference[None, :]


def explain_history(score, sequence, reference, laps, samples, seed):
    from timeshap.explainer import local_event, local_feat

    data = sequence[None, :, :]
    settings = {'rs': seed, 'nsamples': samples}
    # No temporal pruning: explain the full history available at this decision.
    events = local_event(score, data, settings, None, None, reference, 0)
    features = local_feat(score, data, dict(settings, feature_names=FEATURES), None, None, reference, 0)
    # TimeSHAP Event -1 is the last event; Event -2 is the preceding one, etc.
    events['Tour'] = [int(laps[int(label.split()[-1])]) for label in events['Feature']]
    events = events.sort_values('Tour').reset_index(drop=True)
    predicted = float(score(data)[0, 0])
    reference_score = float(score(np.repeat(reference[None, :, :], len(sequence), axis=1))[0, 0])
    delta = predicted - reference_score
    checks = {
        'q_value': predicted, 'reference_q_value': reference_score, 'difference': delta,
        'event_additivity_residual': float(events['Shapley Value'].sum() - delta),
        'feature_additivity_residual': float(features['Shapley Value'].sum() - delta),
    }
    if not np.isfinite(list(checks.values())).all():
        raise RuntimeError('TimeSHAP a produit des valeurs non finies.')
    return events, features, checks


def current_features(score, history, reference, samples, seed):
    from timeshap.explainer import local_feat

    # Reuse the unchanged prefix LSTM state for every perturbation of the current lap.
    hidden = None
    with torch.inference_mode():
        if len(history) > 1:
            _, hidden = score.network(torch.from_numpy(score.encode(history[None, :-1])))

    def evaluate(batch):
        values = []
        with torch.inference_mode():
            for start in range(0, len(batch), score.batch_size):
                x = torch.from_numpy(score.encode(batch[start:start + score.batch_size]))
                recurrent = None if hidden is None else tuple(h.expand(-1, len(x), -1).contiguous() for h in hidden)
                q, _ = score.network(x, recurrent)
                values.append(q[:, -1, score.action].numpy())
        return np.concatenate(values)[:, None]

    data = history[None, -1:]
    table = local_feat(evaluate, data, dict(rs=seed, nsamples=samples, feature_names=FEATURES),
                       None, None, reference, 0)
    baseline = float(evaluate(reference[None])[0, 0])
    residual = float(evaluate(data)[0, 0] - baseline - table['Shapley Value'].sum())
    return table, baseline, residual


def audit_current_features(network, processor, races, reference, samples, rng):
    """Evaluate the local additive approximation on a new partial observation."""
    records = []
    for race_index, race in enumerate(races[:10]):
        indices = rng.choice(len(race.states), min(10, len(race.states)), replace=False)
        for i in indices:
            action = int(race.labels[i])
            score = SequenceScore(network, processor, action)
            history = race.states[:i + 1]
            table, baseline, _ = current_features(score, history, reference, samples, int(rng.integers(2**31)))
            weights = table.set_index('Feature').loc[FEATURES, 'Shapley Value'].to_numpy()
            keep = rng.choice(len(FEATURES), int(rng.integers(1, len(FEATURES))), replace=False)
            masked = history.copy()
            masked[-1] = reference[0]
            masked[-1, keep] = history[-1, keep]
            actual = float(score(masked[None])[0, 0])
            approximate = float(baseline + weights[keep].sum())
            records.append(dict(test_race=race_index + 1, lap=int(race.laps[i]), action=action,
                                kept_features=','.join(FEATURES[k] for k in sorted(keep)), drqn_q=actual,
                                additive_q=approximate, absolute_error=abs(actual - approximate)))
    return records
