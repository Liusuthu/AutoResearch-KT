import unittest

import numpy as np

from baselines.bestlr.run import encode


class BaselineComparisonTests(unittest.TestCase):
    def test_bestlr_uses_all_current_kcs_and_only_past_answers(self):
        data = {"q": np.array([[1, 2, 1, 2], [2, 1, 0, 0]]),
                "c": np.array([[[1, 2], [2, 0], [1, 2], [2, 0]], [[2, 0], [1, 2], [0, 0], [0, 0]]]),
                "y": np.array([[1, 0, 0, 1], [1, 1, -1, -1]]),
                "fold": np.array([1, 3])}
        X, y, folds, _ = encode(data, 2, 2)
        # Third question: item 1, KCs 1/2, one and two prior attempts, one win each.
        expected = [1, 0, 1, 1, np.log(2), np.log(3), np.log(2), np.log(2),
                    np.log(2), np.log(2), np.log(3), np.log(2)]
        np.testing.assert_allclose(X.toarray()[1], expected)
        np.testing.assert_array_equal(folds, [1, 1, 1, 3])
        np.testing.assert_array_equal(y, [0, 0, 1, 1])
        modified = data["y"].copy()
        modified[0, 2:] = 1 - modified[0, 2:]
        other, *_ = encode({**data, "y": modified}, 2, 2)
        np.testing.assert_array_equal(X.toarray()[:2], other.toarray()[:2])


if __name__ == "__main__":
    unittest.main()
