"""Explain a saved single-driver DRQN. Run with python -m explainability.run."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import random
from tempfile import mkdtemp

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.tree import export_text
from .reading import describe

from machine_learning.src.recurrent_q_network import load_recurrent_q_network
from machine_learning_rl_training.src.rl_environment_single_agent import RaceSimulation
from .attribution import FEATURES, SequenceScore, audit_current_features, current_features, explain_history, reference_event
from .counterfactual import closest, domains, leaf_boxes
from .oracle import rollout
from .viper import decision_path, fit, metrics

ROOT = Path(__file__).resolve().parents[1]


def plot_results(output, features, log, report):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout='constrained')
    sorted_features = features.sort_values('Shapley Value')
    axes[0].barh(sorted_features['Feature'], sorted_features['Shapley Value'])
    axes[0].set(xlabel='Contribution à Q', title='TimeSHAP au tour expliqué')
    axes[1].plot([r['iteration'] for r in log], [r['validation_accuracy'] for r in log])
    axes[1].set(xlabel='Itération VIPER', ylabel='Accord avec le DRQN', ylim=(0, 1.02))
    matrix = np.array(report['test']['confusion'])
    axes[2].imshow(matrix, cmap='Blues')
    for index, value in np.ndenumerate(matrix):
        axes[2].text(index[1], index[0], str(value), ha='center', va='center',
                     color='white' if value > matrix.max() / 2 else 'black')
    labels = report['actions']
    axes[2].set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels, yticklabels=labels,
                xlabel='Arbre', ylabel='DRQN', title='Décisions sur les courses de test')
    fig.savefig(output / 'explanations.png', dpi=150)
    plt.close(fig)


def run(args):
    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    folder = ROOT / 'machine_learning_rl_training/output'
    model = args.model or folder / f'nn_reinforcement_drqn_{args.race}.pt'
    prep = args.preprocessor or folder / f'preprocessor_reinforcement_drqn_{args.race}.pkl'
    network = load_recurrent_q_network(model)
    with prep.open('rb') as stream:
        processor = pickle.load(stream)
    env = RaceSimulation(f'pars_{args.race}.ini', 'pars_mcs.ini', controlled_driver=args.driver)
    if (env.observation_spec().shape != (network.observation_size,) or
            network.no_actions != len(env.available_compounds) + 1 or
            env.cat_preprocessor.cat_dict != processor.cat_dict or
            any(not np.array_equal(processor.col_info[i]['bins'], env.cat_preprocessor.col_info[i]['bins'])
                for i in range(7))):
        raise ValueError('Checkpoint et préprocesseur incompatibles avec la course.')
    score = SequenceScore(network, processor, action=0)
    train_rng, sampling, val_rng, test_rng, bg_rng, audit_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence(args.seed).spawn(6)]
    local = rollout(env, score, args.seed, until=args.lap)
    score.action = int(local.labels[-1])
    history = local.states
    np.testing.assert_allclose(score(history[None])[0, 0], local.q[-1, score.action], atol=1e-5)
    background = [rollout(env, score, s, until=args.lap).states
                  for s in bg_rng.integers(2**32, size=args.background_races)]
    reference = reference_event(background)
    events, features, checks = explain_history(score, history, reference, local.laps, args.samples, args.seed)
    current, baseline, residual = current_features(score, history, reference, args.samples, args.seed)
    validation = [rollout(env, score, s) for s in val_rng.integers(2**32, size=args.validation_races)]
    tree, log = fit(env, score, train_rng, sampling, args.iterations, args.races_per_iteration, args.depth, validation)
    test = [rollout(env, score, s) for s in test_rng.integers(2**32, size=args.test_races)]
    fidelity = audit_current_features(network, processor, test, reference, args.samples, audit_rng)
    boxes, grids = list(leaf_boxes(tree)), domains(env)
    labels = ['Rester'] + list(env.available_compounds)
    student = int(tree.predict(history[-1:])[0])
    alternatives = []
    for action in range(len(labels)):
        if action == student:
            continue
        cf = closest(tree, boxes, history[-1], action, grids)
        if cf is None:
            alternatives.append(dict(target=action, reachable=False))
            continue
        perturbed = history.copy()
        perturbed[-1] = cf['state']
        with torch.inference_mode():
            q, _ = network(torch.from_numpy(score.encode(perturbed[None])))
        cf.update(reachable=True, oracle_action=int(q[0, -1].argmax()))
        alternatives.append(cf)

    # One random decision and alternative per held-out race, including unreachable targets.
    audit = []
    for trajectory in test:
        state = trajectory.states[audit_rng.integers(len(trajectory.states))]
        predicted = int(tree.predict(state[None])[0])
        target = int(audit_rng.choice([a for a in range(len(labels)) if a != predicted]))
        cf = closest(tree, boxes, state, target, grids)
        audit.append(dict(target=target, reachable=cf is not None, distance=cf['distance'] if cf else None,
                          changes=len(cf['changes']) if cf else None))

    args.output.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix=f'{args.race}_{args.driver}_lap{args.lap}_', dir=args.output))
    report = dict(settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  model=model.name, model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                  preprocessor_sha256=hashlib.sha256(prep.read_bytes()).hexdigest(),
                  actions=labels, category_codes=processor.cat_dict, reference=reference[0].tolist(),
                  q=local.q[-1].tolist(), oracle_action=score.action, tree_action=student,
                  timeshap=dict(**checks, current_reference_q=baseline, current_residual=residual,
                                perturbation_mae=float(np.mean([r['absolute_error'] for r in fidelity])),
                                benchmark_decisions=len(fidelity)),
                  best_iteration=max(log, key=lambda x: x['validation_accuracy'])['iteration'],
                  test=metrics(tree, test, len(labels)), path=decision_path(tree, history[-1]),
                  counterfactuals=alternatives)
    for name, table in [('current_features', current), ('history_features', features), ('events', events),
                        ('viper_iterations', pd.DataFrame(log)), ('counterfactual_audit', pd.DataFrame(audit)),
                        ('timeshap_audit', pd.DataFrame(fidelity))]:
        table.to_csv(output / f'{name}.csv', index=False)
    pd.DataFrame(history, columns=FEATURES, index=local.laps).to_csv(output / 'history.csv', index_label='tour')
    (output / 'tree.txt').write_text(export_text(tree, feature_names=FEATURES, max_depth=tree.get_depth(),
                                                 decimals=6), encoding='utf-8')
    with (output / 'tree.pkl').open('wb') as stream:
        pickle.dump(tree, stream)
    (output / 'summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
                                         encoding='utf-8')
    (output / 'decision.txt').write_text(describe(report, env.race.race_pars['tot_no_laps'], env.race.no_drivers),
                                         encoding='utf-8')
    plot_results(output, current, log, report)
    print(output, flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--race', default='Spa_2019')
    parser.add_argument('--driver', default='HAM')
    parser.add_argument('--model', type=Path)
    parser.add_argument('--preprocessor', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=ROOT / 'Results' / 'explainability')
    for name, default in [('lap', 10), ('samples', 512), ('iterations', 50), ('races-per-iteration', 2),
                          ('depth', 5), ('background-races', 3), ('validation-races', 10), ('test-races', 100)]:
        parser.add_argument('--' + name, type=int, default=default)
    args = parser.parse_args()
    if any(v < 1 for k, v in vars(args).items() if isinstance(v, int) and k != 'seed') or not 0 <= args.seed < 2**32:
        parser.error('Paramètres entiers positifs et graine entre 0 et 2**32 - 1 attendus.')
    if args.samples < 2:
        parser.error('--samples doit être au moins égal à 2.')
    run(args)


if __name__ == '__main__':
    main()
