"""Round zero, proposal inputs and recovery for selectable KT starting models."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from evaluate import estimator, recipe
from experiments.pipeline import Pipeline
from experiments.runner import execute
from research import ROOT, digest, dump, read
from score import summarize
from verify_run import SOURCES, AuditError, audit


class SeedModelTests(unittest.TestCase):
    def test_presets_share_inputs_and_default_preserves_original_source(self):
        original = ROOT / "train.py"
        baseline = recipe(original)
        self.assertEqual(Pipeline([]).seed()[0], original.read_bytes())
        source = Path(self.enterContext(TemporaryDirectory())) / "train.py"
        for name in ("hist", "extra", "logit"):
            with self.subTest(name=name):
                pipeline = Pipeline([], seed_model=name)
                self.assertEqual(pipeline.manifest()["seed_model"], name)
                source.write_bytes(pipeline.seed()[0])
                spec = recipe(source)
                self.assertEqual(spec["use"], baseline["use"])
                self.assertEqual(spec["derive"], baseline["derive"])
                self.assertEqual([m["type"] for m in spec["models"]], [name])
                estimator(spec["models"][0])  # Check the evaluator's parameter bounds.

    def make_run(self):
        data = Path(self.enterContext(TemporaryDirectory()))
        run = data / "run"
        run.mkdir()
        np.savez(data / "dev.npz", uid=np.arange(5), fold=np.arange(5), y=np.tile([0, 1, 0], (5, 1)))
        meta = dict(max_length=3, dev=dict(sha256=digest(data / "dev.npz"), students=5,
                                          sequences=5, predictions=10))
        dump(data / "meta.json", meta)
        args = SimpleNamespace(model="offline", timeout=5, rounds=1, final_test=False)
        manifest = dict(model=args.model, rounds=args.rounds, timeout=args.timeout, data=meta,
                        hashes={name: digest(ROOT / name) for name in SOURCES})
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch("experiments.runner.DATA", data))
        self.enterContext(patch("research.config", side_effect=lambda _: manifest.copy()))
        scores = [summarize([dict(auc=auc, accuracy=.5, logloss=.6, n=2)] * 5) for auc in (.7, .6)]
        assess = self.enterContext(patch("experiments.runner.assess", side_effect=scores))
        return args, run, data, assess

    def test_seed_is_visible_to_first_proposal_and_locked_on_resume(self):
        args, run, data, assess = self.make_run()
        plugins = [{"name": "replay"}]
        pipeline = Pipeline(plugins, args.rounds, seed_model="logit")
        execute(args, run, pipeline)

        seed, hypothesis = pipeline.seed()
        prompt = read(run / "round-01/prompt.json")["context"]
        self.assertEqual(prompt["incumbent_train.py"], seed.decode())
        self.assertEqual(prompt["results"][0]["hypothesis"], hypothesis)
        self.assertEqual((run / "best.py").read_bytes(), seed)
        self.assertEqual(audit(run, data, validation_only=True)["selected"]["round"], 0)
        execute(args, run, pipeline)
        with self.assertRaisesRegex(ValueError, "new --run"):
            execute(args, run, Pipeline(plugins, args.rounds, seed_model="extra"))
        self.assertEqual(assess.call_count, 2)

    @patch.dict("os.environ", {"LONGCAT_API_KEY": "offline-test-only"})
    @patch("experiments.chat._post")
    def test_agent_designs_and_archives_seed_once_before_replay(self, post):
        args, run, data, assess = self.make_run()
        pipeline = Pipeline([{"name": "replay"}], args.rounds, seed_model="agent")
        spec = {"use": ["ability"], "derive": {},
                "models": [{"type": "logit", "weight": 1, "params": {"C": .5}}]}
        reply = {"hypothesis": "Start with smoothed ability.", "recipe": spec}
        usage = {"total_tokens": 37}
        post.return_value.json.return_value = {
            "choices": [{"message": {"content": json.dumps(reply)}}], "usage": usage,
        }
        execute(args, run, pipeline)
        seed = run / "round-00"
        context = json.loads(post.call_args.args[0]["messages"][1]["content"])
        self.assertEqual(context, read(seed / "prompt.json")["context"])
        self.assertEqual(set(context), {"round", "rounds", "features", "model_parameter_ranges", "results"})
        self.assertEqual((context["round"], context["results"]), (0, []))
        proposal = read(seed / "proposal.json")
        self.assertEqual(proposal["recipe"], spec)
        self.assertEqual(recipe(seed / "train.py"), spec)
        self.assertEqual(proposal["usage"], usage)
        self.assertEqual(read(seed / "record.json")["usage"], usage)
        self.assertEqual(read(run / "round-01/proposal.json")["calls"], [])

        self.assertEqual(audit(run, data, validation_only=True)["selected"]["round"], 0)
        execute(args, run, pipeline)
        post.assert_called_once()
        self.assertEqual(assess.call_count, 2)
        proposal["calls"].clear()
        dump(seed / "proposal.json", proposal)
        with self.assertRaises(AuditError):
            audit(run, data, validation_only=True)
