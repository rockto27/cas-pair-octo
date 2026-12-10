"""Whole runs in the 2D sim: a dog herds the sheep through a 40 cm opening in a fenced pen."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
import sim   # noqa: E402


@pytest.mark.parametrize('sheep, dog', [
    ((0.0, 0.0, 0.0), (0.0, -1.2)),       # straight below the opening
    ((0.6, -0.5, 1.0), (0.3, -1.3)),      # off to the side
    ((-0.8, 0.3, 3.0), (-0.5, -0.8)),     # facing away, close to the top fence
    ((1.0, -1.0, -1.5), (0.2, -1.3)),     # near the right fence
])
def test_herded_through_opening(sheep, dog):
    r = sim.run(sheep, dog)
    assert r['result'] == 'through', f"{r['result']} after {r['time']:.1f} s"


def test_never_through_a_too_narrow_opening():
    r = sim.run((0.0, 0.0, 0.0), (0.0, -1.2), opening=0.16, seconds=40)   # robot is 18 cm wide
    assert r['result'] != 'crashed' and r['result'] != 'through'
