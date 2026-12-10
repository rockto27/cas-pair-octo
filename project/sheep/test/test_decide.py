"""Sheep decision logic, without ROS:  python3 -m pytest test/   (in the package folder)."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from sheep.decide import Params, decide, find_dog, pick_direction   # noqa: E402
import sim                                                         # noqa: E402

P = Params()
INC = math.radians(1)


def scan_args(ranges):
    return dict(angle_min=0.0, angle_increment=INC, ranges=ranges, range_min=0.12, range_max=3.5)


def dog_at(x, y, facing=math.pi):
    """Scan from a sheep at the origin facing +x, with the dog centred at (x, y)."""
    return sim.scan((0.0, 0.0, 0.0), [], (x, y, facing))


def test_no_dog_in_empty_room():
    assert find_dog(**scan_args([float('inf')] * 360), p=P) is None


def test_dog_found_ahead():
    # head-on, the back legs hide behind the front legs: the sheep sees the front pair,
    # so the estimate is ~0.2 m nearer than the dog's centre - fine for fleeing
    d = find_dog(**scan_args(dog_at(1.0, 0.0)), p=P)
    assert d is not None and 0.7 < d[0] < 1.05 and abs(d[1]) < 0.1


def test_dog_found_behind_left():
    d = find_dog(**scan_args(dog_at(-0.8, 0.6)), p=P)
    assert d is not None and abs(math.atan2(d[1], d[0]) - math.atan2(0.6, -0.8)) < 0.2


def test_dog_side_on_two_legs_still_found():
    # dog side-on: front and back legs hide each other, only ~2 leg objects
    d = find_dog(**scan_args(dog_at(1.2, 0.0, facing=math.pi / 2)), p=P)
    assert d is not None


def test_wall_is_not_a_dog():
    walls = [((1.0, -2.0), (1.0, 2.0))]
    assert find_dog(**scan_args(sim.scan((0, 0, 0), walls, None)), p=P) is None


def test_single_leg_is_not_a_dog():
    r = [float('inf')] * 360
    r[0] = r[1] = 1.0      # one thin object, e.g. a chair leg
    assert find_dog(**scan_args(r), p=P) is None


def test_open_space_goes_where_wanted():
    assert pick_direction(**scan_args([float('inf')] * 360), wanted=2.0, p=P) == 2.0


def test_wall_ahead_slides_along_it():
    walls = [((0.4, -3.0), (0.4, 3.0))]       # wall 0.4 m ahead, wanted: straight into it
    d = pick_direction(**scan_args(sim.scan((0, 0, 0), walls, None)), wanted=0.0, p=P)
    assert d is not None and abs(d) > math.radians(30)     # turns to go along the wall


def test_goes_through_opening_ahead():
    # wall 0.5 m ahead with a 40 cm opening straight ahead
    walls = [((0.5, -3.0), (0.5, -0.2)), ((0.5, 0.2), (0.5, 3.0))]
    d = pick_direction(**scan_args(sim.scan((0, 0, 0), walls, None)), wanted=0.0, p=P)
    assert d is not None and abs(d) < math.radians(10)


def test_too_narrow_opening_is_not_taken():
    walls = [((0.5, -3.0), (0.5, -0.08)), ((0.5, 0.08), (0.5, 3.0))]   # 16 cm: robot is 18 cm
    d = pick_direction(**scan_args(sim.scan((0, 0, 0), walls, None)), wanted=0.0, p=P)
    assert d is None or abs(d) > math.radians(30)


def test_calm_when_no_dog():
    state = {'fleeing': False, 'last_seen': None}
    lin, ang, mode, _ = decide(state, 0.0, **scan_args([float('inf')] * 360), p=P)
    assert (lin, ang, mode) == (0.0, 0.0, 'calm')


def test_flees_away_from_dog_behind():
    state = {'fleeing': False, 'last_seen': None}
    lin, ang, mode, _ = decide(state, 0.0, **scan_args(dog_at(-0.8, 0.0)), p=P)
    assert mode == 'flee' and lin > 0 and abs(ang) < 0.3       # dog behind: run straight ahead


def test_dog_ahead_turns_first():
    state = {'fleeing': False, 'last_seen': None}
    lin, ang, mode, _ = decide(state, 0.0, **scan_args(dog_at(0.8, 0.0)), p=P)
    assert mode == 'flee' and lin == 0.0 and abs(ang) > 1.0    # dog ahead: turn on the spot


def test_hysteresis():
    state = {'fleeing': False, 'last_seen': None}
    # (the sheep sees the dog's front legs, ~0.22 m nearer than its centre)
    assert decide(state, 0.0, **scan_args(dog_at(-1.6, 0.0)), p=P)[2] == 'calm'   # not close yet
    assert decide(state, 0.1, **scan_args(dog_at(-1.0, 0.0)), p=P)[2] == 'flee'   # close: flee
    assert decide(state, 0.2, **scan_args(dog_at(-1.6, 0.0)), p=P)[2] == 'flee'   # between: keep
    assert decide(state, 0.3, **scan_args(dog_at(-2.2, 0.0)), p=P)[2] == 'calm'   # far: calm


def test_dog_briefly_lost_keeps_running_then_calms():
    state = {'fleeing': False, 'last_seen': None}
    decide(state, 0.0, **scan_args(dog_at(-0.8, 0.0)), p=P)
    empty = scan_args([float('inf')] * 360)
    assert decide(state, 0.5, **empty, p=P)[2] == 'flee (dog lost)'
    assert decide(state, 2.0, **empty, p=P)[2] == 'calm'
