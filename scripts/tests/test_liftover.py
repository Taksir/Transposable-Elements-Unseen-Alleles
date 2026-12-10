import os, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from liftover import Chain

CH = """chain 100 c1 1000 + 0 300 q1 2000 + 100 400 1
100 50 0
150

chain 50 c2 500 + 0 100 q2 600 - 0 100 2
100

"""

class T(unittest.TestCase):
    def test_lift(self):
        with tempfile.NamedTemporaryFile("w", suffix=".chain", delete=False) as f:
            f.write(CH)
        c = Chain(f.name)
        self.assertEqual(c.lift("c1", 1), ("q1", 101))        # first base of block 1
        self.assertEqual(c.lift("c1", 100), ("q1", 200))
        self.assertIsNone(c.lift("c1", 120))                  # gap in target
        self.assertEqual(c.lift("c1", 151), ("q1", 201))      # block 2 starts at t=150, q=100+100=200 -> 1-based 201
        self.assertEqual(c.lift("c2", 1), ("q2", 600))        # minus strand
        self.assertIsNone(c.lift("c3", 5))

if __name__ == "__main__":
    unittest.main()
