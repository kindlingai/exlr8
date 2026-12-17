"""Run from the repository root with python -m unittest tests/test_trellis_search.py."""
import itertools
import unittest

import numpy as np

from benchmarks.trellis_search import search


def enumerate_cycles(costs, bits, boundary):
    mask = (costs.shape[1] >> bits) - 1
    for digits in itertools.product(range(1 << bits), repeat=len(costs)):
        state = boundary
        score = 0
        for row, digit in zip(costs, digits):
            edge = (state << bits) | digit
            score += row[edge]
            state = edge & mask
        if state == boundary:
            yield score


class TrellisSearchTest(unittest.TestCase):
    def check_ring(self, path, size, bits):
        np.testing.assert_array_equal(path >> bits, np.roll(path, 1) % (size >> bits))

    def test_fixed_boundary_matches_exhaustive_search(self):
        rng = np.random.default_rng(23)
        for steps, bits in [(4, 1), (5, 2), (3, 3)]:
            costs = rng.integers(0, 20, (steps, 32))
            for boundary in range(32 >> bits):
                path, bridge = search(costs, bits, boundary=boundary)
                self.assertFalse(bridge)
                self.check_ring(path, 32, bits)
                self.assertEqual(path[0] >> bits, boundary)
                expected = min(enumerate_cycles(costs, bits, boundary))
                self.assertEqual(costs[np.arange(steps), path].sum(), expected)

    def test_open_paths_need_bridge(self):
        # Cheapest prefixes start at 0 and cheapest suffixes end at 1.
        costs = np.array([[0, 1, 9, 9], [9, 0, 9, 0]])
        path, bridge = search(costs, 1)
        self.assertTrue(bridge)
        self.check_ring(path, 4, 1)
        self.assertEqual(costs[np.arange(2), path].sum(), 9)

    def test_bridge_rotates_odd_length_back_to_stream_order(self):
        costs = np.array([
            [14, 15, 22, 28, 1, 4, 24, 28],
            [7, 9, 26, 12, 8, 24, 7, 12],
            [19, 16, 2, 0, 25, 22, 25, 16],
            [24, 9, 13, 23, 3, 9, 3, 13],
            [29, 4, 11, 12, 27, 6, 15, 7],
        ])
        path, bridge = search(costs, 1)
        self.assertTrue(bridge)
        self.check_ring(path, 8, 1)
        self.assertEqual(path[2] >> 1, 1)
        rotated = np.roll(costs, -2, axis=0)
        self.assertEqual(costs[np.arange(5), path].sum(), min(enumerate_cycles(rotated, 1, 1)))

    def test_stream_order(self):
        # Construct indices independently from a circular MSB-first bit stream.
        rng = np.random.default_rng(23)
        for width, bits in [(16, 2), (20, 3), (20, 4), (20, 5)]:
            n = 64 if width == 20 else 256
            tile = "".join(map(str, rng.integers(0, 2, n * bits)))
            ring = tile + tile
            ends = range(len(tile) + bits, len(ring) + 1, bits)
            expected = [int(ring[i - width:i], 2) for i in ends]
            costs = np.ones((n, 1 << width), dtype=np.uint8)
            costs[np.arange(n), expected] = 0
            path, bridge = search(costs, bits)
            del costs
            self.assertFalse(bridge)
            np.testing.assert_array_equal(path, expected)

    def test_ties(self):
        path, bridge = search(np.zeros((5, 16)), 2)
        self.assertFalse(bridge)
        np.testing.assert_array_equal(path, np.zeros(5))
