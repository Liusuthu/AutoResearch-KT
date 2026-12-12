"""Plugin contract and scoring parity on five small synthetic folds."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate as base
from experiments import Plugin
from experiments.evaluation import evaluate, space
from score import metrics, summarize


class ExtraColumn(Plugin):
    def feature_names(self):
        return ["half"]

    def features(self, fields):
        assert list(fields) == base.NAMES
        return {"half": fields["ability"] / 2}


class OffsetModel(Plugin):
    def model_bounds(self):
        return {"offset": {"shift": [0, 0.5]}}

    def estimator(self, name, params):
        class Predictor:
            def fit(self, X, y):
                return self

            def predict_proba(self, X):
                p = X[:, -1] + params["shift"]
                return np.column_stack([1 - p, p])

        return Predictor()


class Report(Plugin):
    def diagnostics(self, fields, y, p):
        assert list(fields) == base.NAMES
        return {"fold": int(fields["attempts"][0]), "n": len(y), "mean_p": float(p.mean())}


class ExperimentEvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "train.py"
        self.make_cache = self.enterContext(patch.object(base, "make_cache", return_value=self.root))
        self.y = np.array([0, 1, 1, 0], dtype=np.int8)
        self.ability = np.array([0.1, 0.9, 0.6, 0.3], dtype=np.float32)
        for fold in range(5):
            V = np.zeros((len(self.y), len(base.NAMES)), dtype=np.float32)
            V[:, base.NAMES.index("ability")] = self.ability
            V[:, base.NAMES.index("attempts")] = fold
            np.savez(self.root / f"{fold}.npz", X=V.repeat(2, axis=0), y=self.y.repeat(2), V=V, v=self.y)
        self.plugins = [ExtraColumn("columns", {}), OffsetModel("models", {}), Report("report", {})]
        self.logit = {"type": "logit", "weight": 3, "params": {}}
        self.offset = {"type": "offset", "weight": 1, "params": {"shift": 0.1}}

    def write(self, use, derive, models):
        spec = {"use": use, "derive": derive, "models": models}
        self.path.write_text(f"RECIPE = {spec!r}\n")

    def test_original_and_extended_design_give_identical_baseline(self):
        self.write(["ability"], {"quarter": "ability / 4"}, [self.logit])
        expected = base.evaluate(self.path, final=True)
        self.assertEqual(space([]), (base.NAMES, base.BOUNDS))
        for plugins in ([], [Plugin("noop", {})], self.plugins):
            with self.subTest(plugins=plugins):
                scores, predictions = evaluate(self.path, plugins, final=True)
                self.assertEqual(scores, expected[0])
                np.testing.assert_array_equal(predictions, expected[1])
        self.make_cache.assert_called_with(True)

    def test_plugin_features_in_use_and_derive_weighted_models_and_diagnostics(self):
        names, bounds = space(self.plugins)
        self.assertEqual(names, base.NAMES + ["half"])
        self.assertEqual(bounds, base.BOUNDS | {"offset": {"shift": [0, 0.5]}})
        self.write([], {"half": "ability / 2", "quarter": "half / 2"}, [self.logit])
        _, baseline = base.evaluate(self.path, final=True)
        self.write(["half"], {"quarter": "half / 2"}, [self.logit, self.offset])
        mixed = [(p * 3 + (self.ability / 4 + 0.1)) / 4 for p in baseline]
        expected = summarize([metrics(self.y, p) for p in mixed])

        scores, predictions = evaluate(self.path, self.plugins)
        self.make_cache.assert_called_with(False)
        self.assertEqual(predictions, [])
        reports = scores.pop("diagnostics")
        self.assertEqual(reports, {"report": [
            {"fold": i, "n": 4, "mean_p": float(p.mean())} for i, p in enumerate(mixed)
        ]})
        self.assertEqual(scores, expected)
        with patch.object(Report, "diagnostics", side_effect=AssertionError("test labels exposed")):
            scores, predictions = evaluate(self.path, self.plugins, final=True)
        self.assertEqual(scores, expected)
        np.testing.assert_array_equal(predictions, mixed)

    def test_registration_rejects_conflicts_and_invalid_bounds(self):
        plugin = Plugin("bad", {})
        for features, models in [
            (["ability"], {}), (["half"], {}), (["new", "new"], {}),
            ([], {"hist": {}}), ([], {"offset": {}}), ([], {"other": {"x": [1, 0]}}),
        ]:
            with self.subTest(features=features, models=models), self.assertRaises(ValueError):
                plugin.feature_names = lambda features=features: features
                plugin.model_bounds = lambda models=models: models
                space(self.plugins + [plugin])

    def test_rejects_executable_recipes_bad_features_and_parameters(self):
        for expr in ["__import__('sys')", "half[0]", "half.mean()"]:
            self.write(["half"], {"bad": expr}, [self.logit])
            with self.subTest(expr=expr), self.assertRaisesRegex(ValueError, "Unsupported"):
                evaluate(self.path, self.plugins)
        self.path.write_text("RECIPE = {}\nraise AssertionError()\n")
        with self.assertRaisesRegex(ValueError, "single RECIPE"):
            evaluate(self.path, self.plugins)
        self.write(["half"], {}, [self.logit])
        for added in [{"ability": [1]}, {"half": [1]}, {"half": np.full(8, np.nan)}]:
            with patch.object(ExtraColumn, "features", return_value=added), self.assertRaises(ValueError):
                evaluate(self.path, self.plugins)
        for params in [{"shift": 1}, {"shift": True}, {"other": 0}]:
            self.write(["half"], {}, [self.offset | {"params": params}])
            with self.subTest(params=params), self.assertRaisesRegex(ValueError, "Invalid parameter"):
                evaluate(self.path, self.plugins)


if __name__ == "__main__":
    unittest.main()
