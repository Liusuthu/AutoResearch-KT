"""Plot tests use a synthetic run, without training data or previous experiments."""
from contextlib import redirect_stdout
import io
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from baselines.references import fixed_data, references
from plot_run import label_positions, plot_run, series
from research import digest, dump, read


class PlotTests(unittest.TestCase):
    def make_run(self, with_test=True):
        run = Path(self.enterContext(TemporaryDirectory()))
        fixed = fixed_data()
        data = {"dev": fixed["dev"]}
        if with_test:
            data["test"] = fixed["test"]
        dump(run / "manifest.json", dict(rounds=3, data=data))
        rows = []
        # Round 1 wins on validation; the higher test score in round 2 cannot change that.
        trials = [("keep", .75, .76), ("keep", .78, .79), ("discard", .77, .80), ("crash", None, None)]
        for i, (status, val, test) in enumerate(trials):
            folder = run / f"round-{i:02d}"
            folder.mkdir()
            record = dict(round=i, status=status)
            checksum = None
            if val is not None:
                record["auc"] = val
                source = folder / "train.py"
                source.write_text(f"RECIPE = {{'index': {i}}}\n")
                checksum = digest(source)
            dump(folder / "record.json", record)
            rows.append(dict(round=i, status=status, recipe_sha256=checksum,
                             validation_auc=val, test={"auc": test} if test is not None else None))
        dump(run / "selection.json", dict(round=1, sha256=rows[1]["recipe_sha256"], val_auc=.78))
        if with_test:
            dump(run / "test.json", rows[1]["test"])
            dump(run / "round_test.json", dict(
                manifest_sha256=digest(run / "manifest.json"),
                selection_sha256=digest(run / "selection.json"),
                test_sha256=data["test"]["sha256"], selected_round=1, rounds=rows))
        return run

    def test_both_splits_and_all_seven_baselines(self):
        methods = {r["name"]: r for r in references()}
        self.assertEqual(len(methods), 7)
        self.assertAlmostEqual(methods["KTST (mean)"]["validation_auc"], .78977, places=5)
        self.assertAlmostEqual(methods["KTST (mean)"]["test_auc"], .79722, places=5)
        run = self.make_run()
        for split, selected, discarded in (("validation", .78, .77), ("test", .79, .80)):
            with self.subTest(split=split), redirect_stdout(io.StringIO()):
                points, winner = series(run, split)
                self.assertEqual(len(points), 4)
                self.assertEqual(winner, 1)
                self.assertEqual(points[winner], ("keep", selected))
                self.assertEqual(points[2], ("discard", discarded))
                self.assertTrue(math.isnan(points[3][1]))
                plot_run(run, split)
                self.assertTrue((run / f"{split}_auc.pdf").read_bytes().startswith(b"%PDF"))
                self.assertTrue((run / f"{split}_auc.png").read_bytes().startswith(b"\x89PNG"))

    def test_validation_does_not_require_test_evidence(self):
        run = self.make_run(with_test=False)
        self.assertEqual(series(run, "validation")[1], 1)
        manifest = read(run / "manifest.json")
        manifest["data"]["dev"]["sha256"] = "other"
        dump(run / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "data differ"):
            series(run, "validation")

    def test_replay_matches_selection_and_recipe(self):
        for key in ("manifest_sha256", "selection_sha256", "test_sha256", "recipe_sha256"):
            with self.subTest(key=key):
                run = self.make_run()
                path = run / "round_test.json"
                data = read(path)
                target = data["rounds"][2] if key == "recipe_sha256" else data
                target[key] = "bad"
                dump(path, data)
                with self.assertRaisesRegex(ValueError, "replay"):
                    series(run, "test")

    def test_missing_replay_requires_final_test(self):
        run = self.make_run()
        (run / "round_test.json").unlink()
        with self.assertRaisesRegex(ValueError, "--final-test"):
            series(run, "test")

    def test_close_baselines_get_separate_labels(self):
        ys = label_positions([.89, .86, .12, .112, .111, .102, .101])
        self.assertTrue(all(.02 <= y <= 1 for y in ys))
        self.assertTrue(all(a - b > .07 for a, b in zip(ys, ys[1:])))


if __name__ == "__main__":
    unittest.main()
