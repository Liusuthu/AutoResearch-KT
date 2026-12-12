"""Regression checks for the shared question-level protocol using synthetic data."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import features
import prepare
import research
from evaluate import design, recipe
from score import score_archive


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_current_and_future_answers_do_not_change_features(self):
        path = self.root / "sequence.npz"
        q = [[3, 3, 8, 2, 8, 3]]
        c = [[[1, 0], [1, 0], [1, 2], [2, 0], [1, 2], [1, 0]]]
        y = np.array([[1, 0, 1, 1, 0, 1]])

        def history(labels):
            np.savez(path, q=q, c=c, y=labels, fold=[0])
            return features.frame(path).drop(columns="y")

        original = history(y)
        for t in range(1, y.shape[1]):
            with self.subTest(target=t):
                changed = y.copy()
                changed[:, t:] = 1 - changed[:, t:]
                # Output row t-1 predicts question t.
                pd.testing.assert_frame_equal(original.iloc[:t], history(changed).iloc[:t])

    def test_fold_caches_keep_source_order_and_exclude_held_students(self):
        path = self.root / "dev.npz"
        folds = np.array([3, 1, 4, 0, 2, 1])
        y = np.array([[1, 0, 0, -1], [1, 0, 1, 1], [0, 1, 0, 1],
                      [0, 1, 1, -1], [0, 0, 0, 1], [1, 1, 1, 0]])
        # Distinct question per learner, with repeats within each learner. The
        # final row is another chunk from the same learner as the second row.
        uid = np.array([11, 12, 13, 14, 15, 12])
        q = np.where(y >= 0, uid[:, None], 0)
        np.savez(path, q=q, c=q[:, :, None], y=y, uid=uid, fold=folds)
        meta = {"dev": {"sha256": prepare.sha(path)}}
        (self.root / "meta.json").write_text(json.dumps(meta))
        with patch.object(features, "ROOT", self.root), patch.object(prepare, "DATA", self.root):
            cache = features.make_cache()
        q_support = features.NAMES.index("qid_support")
        previous = features.NAMES.index("previous")
        for fold in range(5):
            with self.subTest(fold=fold), np.load(cache / f"{fold}.npz") as data:
                for included, xkey, ykey in [(folds != fold, "X", "y"), (folds == fold, "V", "v")]:
                    targets = y[included, 1:]
                    valid = targets >= 0
                    np.testing.assert_array_equal(data[ykey], targets[valid])
                    np.testing.assert_array_equal(data[xkey][:, previous], y[included, :-1][valid])
                    # Cross-fitted training and held-out rows both see zero support.
                    np.testing.assert_array_equal(data[xkey][:, q_support], np.zeros(valid.sum()))

    def test_score_archive_aligns_both_shapes_and_masks_padding(self):
        dataset = self.root / "test.npz"
        output = self.root / "p.npz"
        y = np.array([[1, 0, 1, -1], [0, 1, 0, 1]])
        np.savez(dataset, y=y)
        p = np.tile(np.where(y[:, 1:] >= 0, .1 + .8*y[:, 1:], np.nan), (5, 1, 1))
        p[3] = 1 - p[3]  # A distinct fold verifies the fold axis retains its order.
        for include_initial in (False, True):
            with self.subTest(include_initial=include_initial):
                archive = np.pad(p, ((0, 0), (0, 0), (1, 0)), constant_values=np.nan) if include_initial else p
                np.savez(output, p=archive)
                result = score_archive(dataset, output)
                self.assertEqual([f["auc"] for f in result["folds"]], [1., 1., 1., 0., 1.])
                self.assertEqual([f["n"] for f in result["folds"]], [5] * 5)
        np.savez(output, p=p[:4])
        with self.assertRaisesRegex(ValueError, "Expected five ordered predictions"):
            score_archive(dataset, output)

    def test_selection_rejects_a_modified_recipe(self):
        repo = self.root / "history.git"
        subprocess.run(["git", "init", "--bare", "-q", str(repo)], check=True)
        source = self.root / "train.py"
        source.write_text("RECIPE = {'use': ['ability']}\n")
        commit = research.archive(repo, source, 2, None)
        row = {"round": 2, "commit": commit}
        research.check_archive(repo, row, source)
        source.write_text("RECIPE = {'use': ['streak']}\n")
        with self.assertRaisesRegex(ValueError, "Round 2 snapshot differs"):
            research.check_archive(repo, row, source)

    def test_recipe_with_23_derived_features_builds_all_columns(self):
        source = self.root / "train.py"
        spec = {
            "use": ["wins"],
            "derive": {f"scaled_attempts_{k}": f"attempts * {k}" for k in range(1, 24)},
            "models": [{"type": "logit", "weight": 1, "params": {}}],
        }
        source.write_text(f"RECIPE = {spec!r}\n")
        data = np.zeros((3, len(features.NAMES)), dtype=np.float32)
        data[:, features.NAMES.index("wins")] = [1, 0, 3]
        data[:, features.NAMES.index("attempts")] = [2, 1, 4]
        result = design(data, recipe(source))
        scaled = np.outer([2, 1, 4], np.arange(1, 24))
        np.testing.assert_array_equal(result, np.column_stack(([1, 0, 3], scaled)))


if __name__ == "__main__":
    unittest.main()
