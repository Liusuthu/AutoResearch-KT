"""Test after-lock scoring with the real controller and a tiny synthetic archive."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from subprocess import TimeoutExpired
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments.pipeline import Pipeline
from experiments.retrospective import replay_tests
from experiments.runner import execute
from research import ROOT, digest, dump, read
from score import score_archive, summarize
from verify_run import SOURCES, AuditError


class RetrospectiveTests(unittest.TestCase):
    @staticmethod
    def metrics(auc):
        return summarize([dict(auc=auc, accuracy=.5, logloss=.6, n=2)] * 5)

    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        self.run = root / "search"
        self.run.mkdir()
        self.report = self.run / "round_test.json"
        self.pipeline = Pipeline([{"name": "example_folds"}, {"name": "replay"}], 3)
        meta = {"max_length": 3}
        for split, ids, folds in [("dev", np.arange(5), np.arange(5)), ("test", [5], [-1])]:
            path = root / f"{split}.npz"
            np.savez(path, uid=ids, fold=folds, y=np.tile([1, 0, 1], (len(ids), 1)))
            meta[split] = dict(sha256=digest(path), sequences=len(ids),
                               students=len(ids), predictions=len(ids) * 2)
        dump(root / "meta.json", meta)
        self.enterContext(patch("experiments.runner.DATA", root))
        self.enterContext(patch("experiments.retrospective.DATA", root))
        args = SimpleNamespace(model="offline", rounds=3, timeout=5, final_test=True)
        manifest = dict(model=args.model, rounds=args.rounds, timeout=args.timeout,
                        data=meta, hashes={name: digest(ROOT / name) for name in SOURCES})
        self.enterContext(patch("research.config", return_value=manifest))
        predictions = self.run / "test_predictions.npz"
        np.savez(predictions, p=np.tile([.1, .9], (5, 1, 1)))
        # Round 1 selected, round 2 failed, round 3 discarded.
        self.assess = self.enterContext(patch("experiments.runner.assess"))
        self.assess.side_effect = [self.metrics(.6), self.metrics(.7), ValueError("invalid"),
                                   self.metrics(.65), score_archive(root / "test.npz", predictions)]
        execute(args, self.run, self.pipeline)
        self.assess.reset_mock(side_effect=True)
        self.assess.return_value = self.metrics(.72)

    def replay(self):
        return replay_tests(self.run, self.pipeline, 5)

    def test_only_replay_successful_nonwinners_and_retry_gaps(self):
        before = digest(self.run / "selection.json")
        self.assess.side_effect = [self.metrics(.73), TimeoutExpired("test", 10)]
        report = self.replay()
        self.assertEqual(read(self.report), report)
        rows = report["rounds"]
        self.assertEqual(report["selected_round"], 1)
        self.assertEqual(rows[1]["test"], read(self.run / "test.json"))
        self.assertIsNone(rows[2]["test"])
        self.assertIsNone(rows[3]["test"])
        self.assertIn("TimeoutExpired", rows[3]["error"])
        self.assertEqual(self.assess.call_count, 2)
        for call, i in zip(self.assess.call_args_list, (0, 3)):
            self.assertEqual(call.args[:4], (self.run, self.pipeline, self.run / f"round-{i:02d}/train.py", 10))
            self.assertFalse(call.args[4].parent.exists())
        self.assess.reset_mock(side_effect=True)
        resumed = self.replay()
        self.assertEqual(resumed["rounds"][3]["test"]["auc"], .72)
        self.assertEqual(self.replay(), resumed)
        self.assertEqual(self.assess.call_count, 1)
        self.assertEqual(digest(self.run / "selection.json"), before)

    def test_cache_checks_identity_and_fold_counts(self):
        report = self.replay()
        for key in ("recipe_sha256", "test"):
            if key == "test":
                report["rounds"][0][key]["folds"][0]["n"] += 1
            else:
                report["rounds"][0][key] = "wrong"
            dump(self.report, report)
            self.assess.reset_mock()
            report = self.replay()
            self.assertEqual(self.assess.call_count, 1)
        report["test_sha256"] = "changed"
        dump(self.report, report)
        self.assess.reset_mock()
        self.replay()
        self.assertEqual(self.assess.call_count, 2)

    def test_no_replay_without_verified_selection(self):
        dump(self.run / "selection.json", {"round": 0})
        with self.assertRaises(AuditError):
            self.replay()
        self.assess.assert_not_called()
        self.assertFalse(self.report.exists())
