"""Explain one DRQN decision with TimeSHAP; no training or model modification.

Run from the project directory: python main_explain_drqn_timeshap.py --lap 20
Positive contributions increase the Q-value of the fixed explained action relative
to the reference. They are not probabilities, causal effects or proof of a good strategy.
"""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import pickle
import random

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from machine_learning_rl_training.src.drqn import load_recurrent_q_network
from machine_learning_rl_training.src.rl_environment_single_agent import RaceSimulation


ROOT = Path(__file__).resolve().parent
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


def collect_history(env, network, lap, seed):
    """Greedy policy rollout, stopping BEFORE the action at the requested lap."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    step = env.reset()
    observations, laps, values = [], [], []
    hidden = None
    while not np.any(step.is_last()):
        observations.append(step.observation.copy())
        laps.append(env.race.cur_lap)
        with torch.inference_mode():
            q_values, hidden = network(torch.from_numpy(step.observation), hidden)
        values.append(q_values.numpy().copy())
        if env.race.cur_lap == lap:
            return np.asarray(observations), np.asarray(laps), np.asarray(values)
        step = env.step(int(q_values.argmax().item()))
    raise ValueError(f'Le tour {lap} ne correspond pas à une décision avant la fin de course.')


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


def save_results(output, events, features, sequence, reference, encoded, laps, q_values, metadata):
    output.mkdir(parents=True, exist_ok=True)
    events.to_csv(output / 'events.csv', index=False)
    features.to_csv(output / 'features.csv', index=False)
    history = pd.DataFrame(sequence, columns=FEATURES)
    history.insert(0, 'Tour', laps)
    history.to_csv(output / 'observations.csv', index=False)
    pd.DataFrame(reference, columns=FEATURES).to_csv(output / 'reference.csv', index=False)
    np.savez_compressed(output / 'trajectory.npz', observations=encoded, laps=laps, q_values=q_values)
    (output / 'summary.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), layout='constrained')
    ranked = features.sort_values('Shapley Value')
    axes[0].barh(ranked['Feature'], ranked['Shapley Value'],
                 color=['#238b45' if x >= 0 else '#cb3335' for x in ranked['Shapley Value']])
    axes[0].axvline(0, color='black', linewidth=0.6)
    axes[0].set_title('Contribution des variables sur tout l’historique')
    axes[0].set_xlabel('Contribution à la valeur Q expliquée')
    axes[1].bar(events['Tour'], events['Shapley Value'],
                color=['#238b45' if x >= 0 else '#cb3335' for x in events['Shapley Value']])
    axes[1].axhline(0, color='black', linewidth=0.6)
    axes[1].set_title('Contribution des tours précédents et du tour actuel')
    axes[1].set_xlabel('Tour de la décision observée')
    axes[1].set_ylabel('Contribution à la valeur Q expliquée')
    fig.suptitle(f"TimeSHAP — {metadata['driver']}, {metadata['race']}, tour {metadata['lap']}\n"
                 f"Action expliquée : {metadata['explained_action_name']} | référence : médianes et modes")
    fig.savefig(output / 'timeshap.png', dpi=160)
    plt.close(fig)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Expliquer une décision DRQN avec TimeSHAP, sans réentraînement.')
    parser.add_argument('--race', default='Spa_2019')
    parser.add_argument('--driver', default='HAM')
    parser.add_argument('--lap', type=int, default=20, help='Tour à expliquer, avant la décision d’arrêt.')
    parser.add_argument('--model', type=Path, help='Checkpoint DRQN .pt ; déduit de --race par défaut.')
    parser.add_argument('--preprocessor', type=Path, help='Préprocesseur .pkl sauvegardé avec le modèle.')
    parser.add_argument('--action', type=int, help='Action à expliquer ; action choisie par le DRQN par défaut.')
    parser.add_argument('--samples', type=int, default=512, help='Budget de coalitions par explication.')
    parser.add_argument('--background-races', type=int, default=3,
                        help='Courses séparées pour construire la référence.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, help='Dossier de sortie ; dans output/timeshap par défaut.')
    args = parser.parse_args(argv)
    if args.lap < 1 or args.samples < 2 or args.background_races < 1 or args.seed < 0:
        parser.error('lap >= 1, samples >= 2, background-races >= 1 et seed >= 0 sont requis.')
    return args


def main(argv=None):
    args = parse_args(argv)
    folder = ROOT / 'machine_learning_rl_training/output'
    model_path = args.model or folder / f'nn_reinforcement_drqn_{args.race}.pt'
    preprocessor_path = args.preprocessor or folder / f'preprocessor_reinforcement_drqn_{args.race}.pkl'
    for path in (model_path, preprocessor_path):
        if not path.is_file():
            raise FileNotFoundError(f'Fichier absent : {path}. Entraîner un DRQN ou fournir son chemin.')
    # Small CPU recurrent networks are faster and reproducible with one compute thread.
    torch.set_num_threads(1)
    network = load_recurrent_q_network(model_path)
    with preprocessor_path.open('rb') as stream:
        preprocessor = pickle.load(stream)
    env = RaceSimulation(race_pars_file=f'pars_{args.race}.ini', mcs_pars_file='pars_mcs.ini',
                         vse_type='supervised', controlled_driver=args.driver,
                         use_prob_infl=True, create_rand_events=True)
    # Reject incompatible encodings, even if their dimensions happen to match.
    if preprocessor.cat_dict != env.cat_preprocessor.cat_dict or any(
        not np.array_equal(preprocessor.col_info[i]['bins'], env.cat_preprocessor.col_info[i]['bins'])
        for i in range(7)
    ):
        raise ValueError('Le préprocesseur sauvegardé ne correspond pas à cette course.')
    if network.observation_size != env.observation_spec().shape[0] or (
        network.no_actions != int(env.action_spec().maximum) + 1
    ):
        raise ValueError('Les dimensions du modèle ne correspondent pas à cette course.')
    encoded, laps, q_values = collect_history(env, network, args.lap, args.seed)
    chosen = int(q_values[-1].argmax())
    action = chosen if args.action is None else args.action
    score = SequenceScore(network, preprocessor, action)
    sequence = score.decode(encoded)
    # Verify that decoding/re-encoding and full-history inference reproduce the actual decision score.
    np.testing.assert_allclose(score(sequence[None])[0, 0], q_values[-1, action], rtol=1e-5, atol=1e-5)
    background = []
    for index in range(args.background_races):
        history, _, _ = collect_history(env, network, args.lap, args.seed + index + 1)
        background.append(score.decode(history))
    reference = reference_event(background)
    print(f'INFO: TimeSHAP, tour {args.lap}, action {action}, {len(laps)} observations, '
          f'{args.samples} échantillons par explication.', flush=True)
    events, features, checks = explain_history(score, sequence, reference, laps, args.samples, args.seed)
    action_names = ['Rester en piste'] + [f'Arrêt : {x}' for x in env.available_compounds]
    run_name = f'{args.race}_{args.driver}_lap{args.lap}_seed{args.seed}_action{action}'
    output = args.output or folder / 'timeshap' / run_name
    metadata = dict(
        race=args.race, driver=args.driver, lap=args.lap, seed=args.seed, samples=args.samples,
        background_seeds=[args.seed + i + 1 for i in range(args.background_races)],
        model=str(model_path.resolve()), model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
        preprocessor_sha256=hashlib.sha256(preprocessor_path.read_bytes()).hexdigest(),
        chosen_action=chosen, explained_action=action, explained_action_name=action_names[action],
        action_names=action_names, q_values=q_values[-1].tolist(), category_codes=preprocessor.cat_dict,
        versions={name: version(name) for name in ('timeshap', 'shap', 'numpy', 'torch')},
        baseline='Single event: median of numeric features, mode of categories in separate seeded race prefixes. '
                 'Repeated across the explained history. Full history; no pruning.',
        interpretation='Contributions to a fixed action Q-value relative to the reference, not causal effects. '
                       'Feature masking preserves one-hot categories but may produce '
                       'physically unrealizable combinations.',
        **checks,
    )
    save_results(output, events, features, sequence, reference, encoded, laps, q_values, metadata)
    print(f'RESULT: {output.resolve()}')
    print(f'Q(action)={checks["q_value"]:.6f}; Q(référence)={checks["reference_q_value"]:.6f}')
    print('Résidus d’additivité (proches de zéro attendus) : '
          f'tours={checks["event_additivity_residual"]:.3g}, '
          f'variables={checks["feature_additivity_residual"]:.3g}')


if __name__ == '__main__':
    main()
