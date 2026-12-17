"""Whole runs in the 2D sim: a dog herds the sheep through a 40 cm opening in a fenced pen."""
import os
import sys

import math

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


@pytest.mark.parametrize('sheep, dog', [
    ((0.0, 0.0, 0.0), (0.0, -1.2)),
    ((0.6, -0.5, 1.0), (0.3, -1.3)),
    ((-0.8, 0.3, 3.0), (-0.5, -0.8)),
    ((1.0, -1.0, -1.5), (0.2, -1.3)),
])
def test_herded_into_the_bay_and_parked_straight(sheep, dog):
    # the project's pen: a 38 x 60 cm dead-end bay behind the gate. The dog stays outside;
    # the sheep calms down in the narrowing, creeps to the end and parks for the arm
    r = sim.run_bay(sheep, dog)
    assert r['result'] == 'parked', f"{r['result']} after {r['time']:.1f} s"
    x, y, th = r['pose']
    assert 1.5 + 0.3 < y < 1.5 + 0.6                     # all of the robot is inside
    assert abs(x) < 0.03                                  # in the middle
    assert abs(math.atan2(math.sin(th - math.pi / 2), math.cos(th - math.pi / 2))) < math.radians(10)


def test_never_into_a_too_narrow_bay():
    r = sim.run_bay((0.0, 0.0, 0.0), (0.0, -1.2), width=0.16, seconds=40)   # robot is 18 cm wide
    assert r['result'] == 'timeout'
