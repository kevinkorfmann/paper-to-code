import json
from pathlib import Path
import unittest

from demo import A, OMEGA, PSI, STEPS, dense_step, project, trace, update


class TestSketches(unittest.TestCase):
    def test_exact_against_dense_every_step(self):
        state = A
        for (d, left, right), result in zip(STEPS, trace(), strict=True):
            state = dense_step(state, d, left, right)
            residual = [[a - b for a, b in zip(row, anchor, strict=True)]
                        for row, anchor in zip(state, A, strict=True)]
            self.assertEqual(result, project(residual, OMEGA, PSI))

    def test_decay_changes_nonzero_anchor_even_without_write(self):
        ay, az = project(A, OMEGA, PSI)
        d = STEPS[0][0]
        zeros = [0, 0, 0]
        y, z = update(zeros, zeros, ay, az, d, zeros, zeros, OMEGA, PSI)
        self.assertEqual(y, [-2, -d, 0])
        self.assertEqual(z, [-2, -1, 0])

    def test_exact_sketches_do_not_identify_dense_residual(self):
        z = [[0] * 3 for _ in range(3)]
        hidden = [[0] * 3 for _ in range(3)]
        hidden[2][2] = 7
        self.assertNotEqual(z, hidden)
        self.assertEqual(project(z, OMEGA, PSI), project(hidden, OMEGA, PSI))

    def test_replay(self):
        path = Path(__file__).with_name("sample_output.json")
        self.assertEqual(json.loads(json.dumps(trace(), default=str)),
                         json.loads(path.read_text()))


if __name__ == "__main__":
    unittest.main()
