import math
import unittest
from collections import Counter
from unittest.mock import patch

import apex


class ApexTests(unittest.TestCase):
    def test_policy_uses_direct_and_hidden_connections(self):
        weights = [0.0] * apex.WEIGHTS
        inputs = [0.75] + [0.0] * 9
        weights[1] = 1.0    # first input -> first hidden unit
        weights[89] = -0.5  # first input -> first output
        weights[99] = 1.25  # first hidden unit -> first output
        weights[118] = -1.0 # first hidden unit -> second output
        hidden = math.tanh(inputs[0])
        outputs = apex.policy(weights, inputs)
        self.assertEqual(len(outputs), 2)
        self.assertAlmostEqual(outputs[0], math.tanh(-0.5 * inputs[0] + 1.25 * hidden))
        self.assertAlmostEqual(outputs[1], math.tanh(-hidden))
        for output in outputs:
            self.assertTrue(-1.0 <= output <= 1.0)

    def test_training_result_repeats_with_same_seed(self):
        config = dict(generations=2, seed=808, population=16, traffic=0)
        self.assertEqual(apex.train(**config), apex.train(**config))

    def test_held_out_trial_variants_never_select_the_champion(self):
        held_out = {2001, 2002}
        expected = Counter({
            (route, variant): 2
            for route in range(len(apex.ROUTES))
            for variant in held_out
        })
        with patch.object(apex, "evaluate", wraps=apex.evaluate) as tracked:
            result = apex.train(generations=2, seed=808, population=16, traffic=0)
        n_final = sum(expected.values())
        selection = tracked.call_args_list[:-n_final]
        final = tracked.call_args_list[-n_final:]
        self.assertTrue(selection)
        self.assertTrue(held_out.isdisjoint(call.args[2] for call in selection))
        self.assertEqual(Counter(call.args[1:3] for call in final), expected)
        self.assertEqual(
            Counter((trial["route_id"], trial["variant"]) for trial in result["trials"]),
            Counter({case: 1 for case in expected}),
        )

    def test_recording_keeps_outcome_and_includes_last_tick(self):
        weights = [0.0] * apex.WEIGHTS
        args = (weights, 0, 2001, 0)
        normal = apex.evaluate(*args)
        replay = apex.evaluate(*args, replay=True)
        frames = replay.pop("frames")
        self.assertEqual(normal, replay)
        tick = round(replay["seconds"] / apex.DT)
        self.assertGreater(tick, 0)
        self.assertEqual(len(frames), 1 + (tick + 2) // 3)


if __name__ == "__main__":
    unittest.main()
