"""Evaluate literal recipes with explicitly loaded, trusted experiment plugins."""
import ast
import json
import keyword
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import evaluate as base
from score import metrics, summarize

from . import Plugin


def _fields(matrix):
    matrix.flags.writeable = False
    return dict(zip(base.NAMES, matrix.T, strict=True))


class _Space:
    def __init__(self, extensions):
        self.names = list(base.NAMES)
        self.bounds = deepcopy(base.BOUNDS)
        self.features = []
        self.models = {}
        if len({plugin.name for plugin in extensions}) != len(extensions):
            raise ValueError("Duplicate plugin name")
        for plugin in extensions:
            declared = plugin.feature_names()
            if not isinstance(declared, list):
                raise ValueError(f"{plugin.name}.feature_names() must return a list")
            for name in declared:
                if (not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name)
                        or name in self.names or name in base.FUN):
                    raise ValueError(f"Invalid or duplicate feature name: {name}")
                self.names.append(name)
            if declared:
                self.features.append((plugin, set(declared)))
            models = plugin.model_bounds()
            if not isinstance(models, dict):
                raise ValueError(f"{plugin.name}.model_bounds() must return a dictionary")
            for name, params in models.items():
                if not isinstance(name, str) or not name or name in self.bounds or not isinstance(params, dict):
                    raise ValueError(f"Invalid or duplicate model: {name}")
                for key, limits in params.items():
                    if (not isinstance(key, str) or not isinstance(limits, (list, tuple))
                            or len(limits) != 2
                            or not all(type(x) in (int, float) and math.isfinite(x) for x in limits)
                            or limits[0] > limits[1]):
                        raise ValueError(f"Invalid bounds for {name}.{key}")
                self.bounds[name] = deepcopy(params)
                self.models[name] = plugin

    def recipe(self, path):
        if not self.features:
            return base.recipe(path)
        match ast.parse(Path(path).read_text()).body:
            case [ast.Assign(targets=[ast.Name(id="RECIPE")], value=value)]:
                spec = ast.literal_eval(value)
            case _:
                raise ValueError("Expected a single RECIPE assignment")
        if set(spec) != {"use", "derive", "models"} or not set(spec["use"]) <= set(self.names):
            raise ValueError("Unknown input names or recipe keys")
        if not (spec["use"] or spec["derive"]) or not 1 <= len(spec["models"]) <= 3:
            raise ValueError("Invalid recipe size")
        return spec

    def design(self, matrix, spec):
        if not self.features:
            return base.design(matrix, spec)
        inputs = _fields(matrix)
        fields = inputs.copy()
        for plugin, declared in self.features:
            added = plugin.features(inputs.copy())
            if not isinstance(added, dict) or added.keys() != declared:
                raise ValueError(f"{plugin.name} returned undeclared or missing features")
            for name, values in added.items():
                column = np.asarray(values)
                if (column.shape != (len(matrix),) or column.dtype.kind not in "biuf"
                        or not np.isfinite(column).all()):
                    raise ValueError(f"Invalid plugin feature: {name}")
                fields[name] = column

        columns = [fields[name] for name in spec["use"]]
        for name, expr in spec["derive"].items():
            if name in fields or len(expr) > 350:
                raise ValueError("Invalid derived feature")
            with np.errstate(all="ignore"):
                value = base.term(ast.parse(expr, mode="eval").body, fields)
            fields[name] = np.clip(np.broadcast_to(value, (len(matrix),)), -1e6, 1e6)
            columns.append(fields[name])
        result = np.column_stack(columns).astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError("Non-finite feature")
        return result

    def estimator(self, cfg):
        kind, params = cfg["type"], cfg["params"]
        if kind in base.BOUNDS:
            return base.estimator(cfg)
        if kind not in self.models:
            raise ValueError(f"Unknown model: {kind}")
        if not 0 < float(cfg["weight"]) <= 100:
            raise ValueError("weight must be in (0,100]")
        for key, value in params.items():
            limits = self.bounds[kind].get(key)
            if limits is None or type(value) not in (int, float) or not limits[0] <= value <= limits[1]:
                raise ValueError(f"Invalid parameter {kind}.{key}")
        return self.models[kind].estimator(kind, params.copy())


def space(extensions):
    """Return feature names and model parameter ranges in registration order."""
    registry = _Space(extensions)
    return registry.names, registry.bounds


def evaluate(path, extensions, final=False):
    """Use the original five cached splits, weighted probabilities and fixed metrics."""
    registry = _Space(extensions)
    diagnostics = [] if final else [p for p in extensions if type(p).diagnostics != Plugin.diagnostics]
    if not (registry.features or registry.models or diagnostics):
        return base.evaluate(path, final=final)
    spec = registry.recipe(path)
    root = base.make_cache(final)
    folds, probs, validation = [], [], []
    with threadpool_limits(limits=1):
        for fold in range(5):
            with np.load(root / f"{fold}.npz") as data:
                raw = data["V"]
                X = registry.design(data["X"], spec)
                V = registry.design(raw, spec)
                preds, weights = [], []
                for cfg in spec["models"]:
                    learner = registry.estimator(cfg).fit(X, data["y"])
                    output = np.asarray(learner.predict_proba(V))
                    if (output.shape != (len(V), 2) or not np.isfinite(output).all()
                            or np.any((output < 0) | (output > 1))):
                        raise ValueError("Invalid model probabilities")
                    preds.append(output[:, 1])
                    weights.append(cfg["weight"])
                p = np.average(preds, axis=0, weights=weights)
                y = data["v"]
                folds.append(metrics(y, p))
                if final:
                    probs.append(p)
                elif diagnostics:
                    validation.append((raw, y, p))

        # Finish all predictions before any diagnostic can observe validation labels.
        scores = summarize(folds)
        for plugin in diagnostics:
            reports = []
            for raw, y, p in validation:
                report = plugin.diagnostics(_fields(raw), y.copy(), p.copy())
                if not isinstance(report, dict):
                    raise ValueError("Expected a diagnostics dictionary")
                reports.append(json.loads(json.dumps(report, allow_nan=False)))
            if any(reports):
                scores.setdefault("diagnostics", {})[plugin.name] = reports
    return scores, probs
