"""Round policies, plugin composition and recovery on a small development-only run."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments import Plugin, Trial
from experiments.pipeline import Pipeline, load_plugin
from experiments.runner import execute
from experiments import worker
from ideas.replay import Idea as Replay
import research
from score import summarize
from verify_run import audit, AuditError


class PipelineTests(unittest.TestCase):
    def test_signature_check_validates_bound_positional_arguments(self):
        specs = [{"name": "example_folds"}]
        with patch("ideas.example_folds.Idea.accept", lambda self, state, validation: True):
            with self.assertRaisesRegex(ValueError, r"example_folds.accept\(state, proposal, validation\)"):
                Pipeline(specs)
        with patch("ideas.example_folds.Idea.accept", lambda self, s, p, v, threshold=0: True):
            Pipeline(specs)

    def test_worker_stdout_contains_only_the_score(self):
        def noisy_plugin():
            print("diagnostic output")
            return {"auc": .75}

        stdout, stderr = StringIO(), StringIO()
        with patch.object(worker, "_evaluate_run", side_effect=noisy_plugin):
            with redirect_stdout(stdout), redirect_stderr(stderr):
                worker.main()
        self.assertEqual(json.loads(stdout.getvalue()), {"auc": .75})
        self.assertIn("diagnostic output", stderr.getvalue())

    def test_order_namespaces_and_exclusive_hooks(self):
        class Append(Plugin):
            def context(self, state):
                return {"round": state.round}

            def review(self, state, proposal, chat):
                proposal["hypothesis"] += "/" + self.name
                return proposal

        a, b = Append("a", {}), Append("b", {})
        replay = load_plugin({"name": "replay"})
        with patch("experiments.pipeline.load_plugin", side_effect=[a, replay, b]):
            pipeline = Pipeline([{}, {}, {}])
        seed = Trial(0, None, "keep", "seed", "", "", {"auc": .5}, 1, None)
        state = pipeline.state([seed], 10)
        prompt = pipeline.prompt(state)
        self.assertEqual(prompt["context"]["extensions"], {"a": {"round": 1}, "b": {"round": 1}})
        proposal = pipeline.proposal(state, prompt, "offline")
        self.assertTrue(proposal["hypothesis"].endswith("/a/b"))
        self.assertEqual(proposal["calls"], [])
        with patch("experiments.pipeline.load_plugin", side_effect=[replay, Replay("other", {})]):
            with self.assertRaisesRegex(ValueError, "Only one plugin may implement propose"):
                Pipeline([{}, {}])

    def test_config_rejects_mistakes_before_experiments(self):
        for specs in ([{"name": "../other"}], [{"name": "example_folds", "option": {}}],
                      [{"name": "example_folds"}] * 2):
            with self.subTest(specs=specs), self.assertRaises(ValueError):
                Pipeline(specs)
        with self.assertRaisesRegex(ValueError, "ten proposals"):
            Pipeline([{"name": "replay"}], 11)
        with patch("ideas.example_folds.Idea.feature_names", return_value=["missing"]):
            with self.assertRaisesRegex(ValueError, "implement both"):
                Pipeline([{"name": "example_folds"}])


class ResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dev = Path(tmp.name)
        self.run = self.dev / "run"
        self.run.mkdir()
        # There is deliberately no test archive. The search and its audit only need dev.
        np.savez(self.dev / "dev.npz", fold=np.arange(5), uid=np.arange(5),
                 y=np.tile([1, 0, 1], (5, 1)))
        meta = {"max_length": 3, "dev": {"sha256": research.digest(self.dev / "dev.npz"),
                                         "sequences": 5, "students": 5, "predictions": 10}}
        research.dump(self.dev / "meta.json", meta)
        self.args = SimpleNamespace(model="offline", timeout=5, rounds=3, final_test=False)
        manifest = dict(rounds=3, model="offline", timeout=5, data=meta,
                        hashes={k: research.digest(research.ROOT / k)
                                for k in ("program.md", "train.py", "features.py", "evaluate.py",
                                          "prepare.py", "score.py", "research.py")})
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch("experiments.runner.DATA", self.dev))
        self.enterContext(patch("research.config", side_effect=lambda _: manifest.copy()))
        self.score = self.enterContext(patch("experiments.runner.assess"))
        self.specs = [{"name": "example_notes"}, {"name": "replay"}]

    @staticmethod
    def metrics(auc):
        return summarize([dict(auc=auc, accuracy=.5, logloss=.6, n=2)] * 5)

    def run_search(self):
        execute(self.args, self.run, Pipeline(self.specs, 3))

    def test_resume_preserves_saved_proposal_and_rejects_dirty_history(self):
        self.score.side_effect = [self.metrics(.65), self.metrics(.65), KeyboardInterrupt()]
        with self.assertRaises(KeyboardInterrupt):
            self.run_search()
        self.assertFalse((self.run / "round-02/record.json").exists())
        self.score.side_effect = [ValueError("failed evaluation"), self.metrics(.68)]
        with patch.object(Replay, "propose", autospec=True, side_effect=Replay.propose) as propose:
            self.run_search()
            self.assertEqual(propose.call_count, 1)
        self.assertEqual(research.read(self.run / "round-01/record.json")["status"], "discard")
        self.assertEqual(research.read(self.run / "round-02/record.json")["status"], "crash")
        self.assertEqual(audit(self.run, self.dev, validation_only=True)["selected"]["round"], 3)
        self.score.reset_mock()
        self.run_search()
        self.score.assert_not_called()
        self.specs.reverse()
        with self.assertRaisesRegex(ValueError, "Inputs, modules or options changed"):
            self.run_search()
        self.specs.reverse()
        before = (self.run / "results.tsv").read_bytes()
        winner = research.git(self.run / "history.git", "rev-parse", "refs/heads/best")
        research.dump(self.run / "round-03/prompt.json", {})
        with self.assertRaisesRegex(AuditError, "prompt differs"):
            self.run_search()
        self.assertEqual((self.run / "results.tsv").read_bytes(), before)
        self.assertEqual(research.git(self.run / "history.git", "rev-parse", "refs/heads/best"), winner)

    def test_malformed_llm_reply_skips_review_and_resumes_without_repaying(self):
        self.specs = [{"name": "example_folds"}]
        recipe = {"use": ["ability"], "derive": {},
                  "models": [{"type": "hist", "weight": 1, "params": {}}]}
        bad = json.dumps({"hypothesis": "bad", "recipe": {}})
        good = json.dumps({"hypothesis": "complete", "recipe": recipe})
        overflow = good.replace('"weight": 1', '"weight": 1e1000')
        self.score.side_effect = [self.metrics(.65), self.metrics(.66)]
        with patch("experiments.chat.Chat.__call__", side_effect=[bad, overflow, good]) as chat:
            with patch("ideas.example_folds.Idea.review", side_effect=lambda s, p, c: p) as review:
                self.run_search()
                self.run_search()
        self.assertEqual(chat.call_count, 3)
        self.assertEqual(review.call_count, 1)
        self.assertEqual(self.score.call_count, 2)
        for i in (1, 2):
            row = research.read(self.run / f"round-{i:02d}/record.json")
            self.assertEqual(row["status"], "crash")
        self.assertEqual(audit(self.run, self.dev, validation_only=True)["selected"]["round"], 3)

    def test_empty_rejection_message_still_leaves_an_auditable_round(self):
        self.score.return_value = self.metrics(.65)
        with patch.object(Replay, "propose", return_value={"invalid": ""}):
            self.run_search()
        self.assertEqual(audit(self.run, self.dev, validation_only=True)["selected"]["round"], 0)

    def test_explicit_parent_and_selection_policy_replayed_by_auditor(self):
        class Branch(Plugin):
            def choose_parent(self, state):
                return 0

            def accept(self, state, proposal, validation):
                return validation["auc"] >= state.incumbent.auc + .02

        def load(spec):
            return Branch("branch", {}) if spec["name"] == "branch" else load_plugin(spec)

        self.specs.append({"name": "branch"})
        self.score.side_effect = [self.metrics(v) for v in (.60, .67, .68, .69)]
        with patch("experiments.pipeline.load_plugin", side_effect=load):
            self.run_search()
            row = research.read(self.run / "round-02/record.json")
            self.assertEqual(row["parent"], research.read(self.run / "round-00/record.json")["commit"])
            self.assertEqual(row["status"], "discard")
            audit(self.run, self.dev, validation_only=True)
            path = self.run / "round-03/proposal.json"
            data = json.loads(path.read_text())
            data["calls"] = [{"usage": {"total_tokens": 100}}]
            research.dump(path, data)
            with self.assertRaisesRegex(AuditError, "usage differs"):
                audit(self.run, self.dev, validation_only=True)
