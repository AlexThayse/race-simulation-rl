"""Readable local tree rules and counterfactual changes in race units."""
from .attribution import FEATURES


def describe(report, laps, drivers):
    names = report['actions']
    maps = report['category_codes']
    categories = {
        4: {v: k for k, v in maps['cur_compound'].items()},
        6: dict(enumerate(['vert', 'VSC récente', 'VSC prolongée', 'SC récente', 'SC prolongée'])),
        10: {v: k for k, v in maps['driver_initials'].items()},
    }
    for i in [5, 7, 8, 9]:
        categories[i] = {0: 'non', 1: 'oui'}

    def display(i, value):
        if i in categories:
            return categories[i][int(value)]
        physical = [value * laps, 1 + value * (drivers - 1), value * (drivers - 1), value * laps][i]
        unit = ['tour', 'rang', 'places', 'tours de dégradation'][i]
        return f'{physical:.4f} ({unit})'

    lines = [f"Décision du DRQN : {names[report['oracle_action']]}",
             f"Décision de l’arbre : {names[report['tree_action']]}", '', 'Chemin suivi dans l’arbre']
    for rule in report['path']:
        name, op, threshold = rule['feature'], rule['operator'], rule['threshold']
        i = FEATURES.index(name)
        if i in categories:
            allowed = [label for code, label in categories[i].items()
                       if (code <= threshold) == (op == '<=')]
            condition = 'parmi ' + ', '.join(allowed)
        else:
            condition = f'{op} {display(i, threshold)}'
        lines.append(f"{name} {condition} (observé : {display(i, rule['value'])})")
    for cf in report['counterfactuals']:
        lines.extend(['', f"Alternative de l’arbre : {names[cf['target']]}"])
        if not cf['reachable']:
            lines.append('Aucune feuille admissible pour cette action.')
            continue
        for change in cf['changes']:
            i = FEATURES.index(change['feature'])
            lines.append(f"{change['feature']} : {display(i, change['before'])} → {display(i, change['after'])}")
        lines.append(f"Distance : {cf['distance']:.5f}. DRQN sur le dernier état modifié : {names[cf['oracle_action']]}.")
    return '\n'.join(lines)
