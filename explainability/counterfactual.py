"""Nearest feasible point in each target leaf of an axis-aligned classification tree."""
import numpy as np

from .attribution import FEATURES


def leaf_boxes(tree):
    structure = tree.tree_

    def visit(node, lower, upper):
        left, right = structure.children_left[node], structure.children_right[node]
        if left == right:
            action = int(tree.classes_[structure.value[node].argmax()])
            yield action, lower, upper
            return
        f, threshold = structure.feature[node], structure.threshold[node]
        left_upper = upper.copy()
        left_upper[f] = min(upper[f], threshold)
        yield from visit(left, lower, left_upper)
        right_lower = lower.copy()
        right_lower[f] = max(lower[f], threshold)
        yield from visit(right, right_lower, upper)

    yield from visit(0, np.full(tree.n_features_in_, -np.inf), np.full(tree.n_features_in_, np.inf))


def domains(env):
    laps, rivals = env.race.race_pars['tot_no_laps'], env.race.no_drivers - 1
    ranks = np.arange(rivals + 1, dtype=np.float32) / rivals
    categories = [np.asarray(c['bins']) - 0.5 for c in
                  (env.cat_preprocessor.col_info[i] for i in range(7))]
    return [np.arange(1, laps, dtype=np.float32) / laps, ranks, ranks, None, *categories]


def closest(tree, boxes, state, target, grids):
    """L1 on scaled numbers + unit cost per category change. Driver is fixed."""
    best = None
    for label, low, high in boxes:
        if label != target:
            continue
        point = state.copy()
        for i, grid in enumerate(grids):
            if low[i] < float(np.float32(state[i])) <= high[i]:
                continue
            if i == 10:
                break
            if grid is None:  # Continuous normalized degradation age.
                minimum = max(0., low[i])
                lower = np.float32(minimum)
                if float(lower) <= low[i]:
                    lower = np.nextafter(lower, np.float32(np.inf))
                upper = np.float32(min(1., high[i]))
                if float(upper) > high[i]:
                    upper = np.nextafter(upper, np.float32(-np.inf))
                if lower > upper:
                    break
                point[i] = np.clip(state[i], lower, upper)
            else:
                available = grid[(grid.astype(float) > low[i]) & (grid.astype(float) <= high[i])]
                if not available.size:
                    break
                point[i] = available[np.argmin(np.abs(available - state[i]))]
        else:
            changed = np.flatnonzero(point != state)
            distance = float(np.abs(point[:4] - state[:4]).sum() + np.count_nonzero(point[4:] != state[4:]))
            if int(tree.predict(point[None])[0]) != target:
                raise RuntimeError('Projection incompatible avec la feuille cible.')
            key = distance, len(changed)
            if best is None or key < best[0]:
                best = key, dict(target=int(target), distance=distance, state=point.tolist(),
                                 changes=[dict(feature=FEATURES[i], before=float(state[i]), after=float(point[i]))
                                          for i in changed])
    return best[1] if best is not None else None
