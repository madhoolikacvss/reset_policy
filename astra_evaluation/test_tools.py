import unittest
from astra_evaluation.tools import decode, guarded_filter, MOTORS

class BoundaryTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(decode({'name':'move_strings','arguments':dict.fromkeys(MOTORS,'pull_fine')}), [0.1]*4)

    def test_reject_raw_and_extra(self):
        for args in ([1,1,1,1], dict.fromkeys(MOTORS, float('nan')), {'16':'hold'}, dict(dict.fromkeys(MOTORS,'hold'), duration=10)):
            with self.assertRaises(ValueError):
                decode({'name':'move_strings','arguments':args})

    def test_missing_filter_stops(self):
        class Env:
            safety_filter = object()
        with self.assertRaises(RuntimeError):
            guarded_filter(Env(), lambda a: {'reason':'no_filter','action':a})([0]*4)

    def test_rotation(self):
        goals = [(episode-1)%5 for episode in range(1,101)]
        self.assertEqual(goals[:10], list(range(5))*2)
        self.assertEqual([goals.count(i) for i in range(5)], [20]*5)

if __name__ == '__main__':
    unittest.main()
