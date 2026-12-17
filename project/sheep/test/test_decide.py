"""Sheep decision logic, without ROS:  python3 -m pytest test/   (in the package folder)."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from sheep.decide import Params, decide, find_dog, new_state, pick_direction   # noqa: E402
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
    lin, ang, mode, _ = decide(new_state(), 0.0, **scan_args([float('inf')] * 360), p=P)
    assert (lin, ang, mode) == (0.0, 0.0, 'calm')


def test_flees_away_from_dog_behind():
    lin, ang, mode, _ = decide(new_state(), 0.0, **scan_args(dog_at(-0.8, 0.0)), p=P)
    assert mode == 'flee' and lin > 0 and abs(ang) < 0.3       # dog behind: run straight ahead


def test_dog_ahead_turns_first():
    lin, ang, mode, _ = decide(new_state(), 0.0, **scan_args(dog_at(0.8, 0.0)), p=P)
    assert mode == 'flee' and lin == 0.0 and abs(ang) > 1.0    # dog ahead: turn on the spot


def test_hysteresis():
    state = new_state()
    # (the sheep sees the dog's front legs, ~0.22 m nearer than its centre)
    assert decide(state, 0.0, **scan_args(dog_at(-1.6, 0.0)), p=P)[2] == 'calm'   # not close yet
    assert decide(state, 0.1, **scan_args(dog_at(-1.0, 0.0)), p=P)[2] == 'flee'   # close: flee
    assert decide(state, 0.2, **scan_args(dog_at(-1.6, 0.0)), p=P)[2] == 'flee'   # between: keep
    assert decide(state, 0.3, **scan_args(dog_at(-2.2, 0.0)), p=P)[2] == 'flee'   # far, but < 1 s
    assert decide(state, 1.5, **scan_args(dog_at(-2.2, 0.0)), p=P)[2] == 'calm'   # far for 1 s+


def test_dog_briefly_lost_keeps_running_then_calms():
    state = new_state()
    decide(state, 0.0, **scan_args(dog_at(-0.8, 0.0)), p=P)
    empty = scan_args([float('inf')] * 360)
    lin, _, mode, _ = decide(state, 0.5, **empty, p=P)
    assert mode == 'flee' and lin > 0                     # keeps running
    assert decide(state, 2.0, **empty, p=P)[2] == 'calm'


def test_flickering_far_chair_does_not_end_the_flight():
    # from the robot log: dog close, next scan only a far object, next scan dog close again
    state = new_state()
    near, far = scan_args(dog_at(-0.8, 0.0)), scan_args(dog_at(2.0, 0.5))
    modes = [decide(state, 0.2 * k, **(near if k % 2 == 0 else far), p=P)[2] for k in range(10)]
    assert modes == ['flee'] * 10


def test_two_dogs_flee_between_them():
    # one dog behind-left, one behind-right: run straight ahead, not into either
    walls = []
    r1 = sim.scan((0, 0, 0), walls, (-0.8, 0.6, 0.0))
    r2 = sim.scan((0, 0, 0), walls, (-0.8, -0.6, 0.0))
    both = [min(a, b) for a, b in zip(r1, r2)]
    lin, ang, mode, _ = decide(new_state(), 0.0, **scan_args(both), p=P)
    assert mode == 'flee' and lin > 0 and abs(ang) < 0.3


def test_standing_between_feet_is_not_a_dog_on_top_of_the_sheep():
    # two "legs" left and right of the sheep, 0.25 m away: not one dog centred on the sheep
    r = [float('inf')] * 360
    for i in (88, 89, 90, 91, 92, 268, 269, 270, 271, 272):
        r[i] = 0.25
    d = find_dog(**scan_args(r), p=P)
    assert d is None or math.hypot(*d) > 0.2


def test_direction_is_smoothed():
    # dog jumps from behind to behind-left between two scans: the flee direction turns, but
    # only part of the way in one tick
    state = new_state()
    decide(state, 0.0, **scan_args(dog_at(-0.8, 0.0)), p=P)
    first = state['away']
    decide(state, 0.1, **scan_args(dog_at(-0.6, 0.6)), p=P)
    target = math.atan2(-0.6, 0.6)
    assert abs(first) < 0.1 and 0 < abs(state['away']) < abs(target)


# ---------------------------------------------------------------- possible and confirmed dogs
def kinds(ranges):
    from sheep.decide import leg_groups
    return sorted(why for _, why in leg_groups(**scan_args(ranges), p=P))


def legs_at(points):
    """A scan with a thin 2-ray object (a leg) at each (bearing_deg, distance)."""
    r = [float('inf')] * 360
    for b, d in points:
        r[b % 360] = r[(b + 1) % 360] = d
    return r


def test_one_leg_is_not_a_dog_two_or_three_are_possible_four_are_confirmed():
    assert kinds(legs_at([(0, 1.0)])) == ['1 leg']
    assert kinds(legs_at([(0, 1.0), (10, 1.0)])) == ['possible dog']
    assert kinds(legs_at([(0, 1.0), (10, 1.0), (20, 1.0)])) == ['possible dog']
    assert kinds(legs_at([(0, 1.0), (10, 1.0), (20, 1.0), (30, 1.0)])) == ['dog']


def test_head_on_go2_shows_two_legs_a_possible_dog_and_the_sheep_still_flees():
    assert kinds(dog_at(-0.8, 0.0, facing=0.0)) == ['possible dog']
    assert decide(new_state(), 0.0, **scan_args(dog_at(-0.8, 0.0, facing=0.0)), p=P)[2] == 'flee'


def test_five_legs_in_a_row_are_two_possible_dogs_and_the_sheep_flees():
    # 5 thin things in a row, 14 cm apart: not a Go2's footprint, so no confirmed dog - but
    # two possible dogs (3 + 2 legs), and the sheep runs from them
    five = legs_at([(164, 1.0), (172, 1.0), (180, 1.0), (188, 1.0), (196, 1.0)])
    assert kinds(five) == ['possible dog', 'possible dog']
    lin, ang, mode, _ = decide(new_state(), 0.0, **scan_args(five), p=P)
    assert mode == 'flee' and lin > 0           # all behind: runs straight ahead


def legs_xy(points):
    """A scan with a thin leg at each (x, y) - bearings rounded to whole degrees."""
    return legs_at([(round(math.degrees(math.atan2(y, x))), math.hypot(x, y)) for x, y in points])


def test_go2_with_a_person_next_to_it_is_a_dog_and_a_possible_dog():
    # the Go2 1 m behind, turned so all 4 legs show, and the safety person's two feet beside
    # it: 6 legs close together = the Go2 (a confirmed dog) and the feet (a possible dog)
    go2 = sim.legs_world((-1.0, 0.0, 0.6))
    feet = [(-0.684, -0.462), (-0.808, -0.280)]           # ~30 cm from the Go2's nearest legs
    r = legs_xy(go2 + feet)
    from sheep.decide import leg_groups
    groups = leg_groups(**scan_args(r), p=P)
    assert sorted(why for _, why in groups) == ['dog', 'possible dog']
    dog = [g for g, why in groups if why == 'dog'][0]
    assert all(min(math.dist(q, leg) for leg in go2) < 0.05 for q in dog)   # the Go2's own legs
    assert decide(new_state(), 0.0, **scan_args(r), p=P)[2] == 'flee'


def test_feet_close_to_the_dog_do_not_steal_its_legs():
    # the tightest 4 legs would be the 2 feet + 2 dog legs; the most dog-like are the Go2's
    go2 = sim.legs_world((-1.0, 0.0, 0.6))
    for feet in ([(-0.684, -0.462), (-0.808, -0.280)], [(-0.70, -0.33), (-0.82, -0.20)]):
        from sheep.decide import leg_groups
        r = legs_xy(go2 + feet)
        dog = [g for g, why in leg_groups(**scan_args(r), p=P) if why == 'dog']
        assert len(dog) == 1 and all(min(math.dist(q, leg) for leg in go2) < 0.05 for q in dog[0])


def test_dog_legs_and_feet_partly_hidden_are_two_possible_dogs():
    # the lidar sees only 3 of the Go2's legs, plus 2 feet: no 4 of them are a Go2's
    # footprint, so 2 possible dogs (the 3 legs, the 2 feet) - and the sheep flees
    r = sim.scan((0, 0, 0), [], (-1.0, 0.0, 0.6))
    feet = legs_at([(145, 1.05), (151, 1.1)])
    both = [min(a, b) for a, b in zip(r, feet)]
    assert kinds(both) == ['possible dog', 'possible dog']
    assert decide(new_state(), 0.0, **scan_args(both), p=P)[2] == 'flee'


def test_two_dogs_side_by_side_are_two_dogs():
    walls = []
    a = sim.scan((0, 0, 0), walls, (-1.2, 0.35, math.pi / 2 + 0.5))
    b = sim.scan((0, 0, 0), walls, (-1.2, -0.35, math.pi / 2 + 0.5))
    both = [min(x, y) for x, y in zip(a, b)]
    k = kinds(both)
    assert k.count('dog') + k.count('possible dog') == 2


def test_a_chain_of_legs_longer_than_a_dog_is_split():
    # 4 legs in a row, 0.5 m apart: one group (each within leg_group of the next), but 1.5 m
    # long - not one dog. Split into dog-sized parts.
    chain = legs_at([(-30, 1.0), (0, 1.0), (30, 1.0), (60, 1.0)])   # ~0.52 m apart
    assert 'dog' not in kinds(chain)


def test_many_legs_are_split_quickly():
    import time
    many = legs_at([(b, 1.5) for b in range(-170, 170, 6)])     # 57 legs ~16 cm apart in a ring
    t = time.perf_counter()
    k = kinds(many)
    assert time.perf_counter() - t < 0.5
    assert k.count('dog') + k.count('possible dog') >= 15     # not Go2-shaped: possible dogs


# ---------------------------------------------------------------- near a fence: wanted vs chosen
def test_fence_closer_than_look_ahead_bends_the_chosen_direction():
    # fence 0.35 m to the right, dog behind-left: straight away from the dog would be into
    # the fence, so the sheep slides along it - chosen differs from wanted
    walls = [((-3.0, -0.35), (3.0, -0.35))]
    r = sim.scan((0, 0, 0), walls, (-0.6, 0.6, -0.8))
    state = new_state()
    decide(state, 0.0, **scan_args(r), p=P)
    seen = state['seen']
    assert seen['wanted'] < -0.3                                # wants ahead-right, into the fence
    assert seen['direction'] is not None and seen['direction'] > seen['wanted'] + 0.3
    assert any(a <= seen['wanted'] <= b or a <= seen['wanted'] + 2 * math.pi <= b
               for a, b in seen['blocked'])                     # because that way is blocked


def test_fence_further_than_look_ahead_does_not_bend_it():
    walls = [((-3.0, -0.9), (3.0, -0.9))]                       # 0.9 m away: beyond look_ahead
    r = sim.scan((0, 0, 0), walls, (-0.6, 0.6, -0.8))
    state = new_state()
    decide(state, 0.0, **scan_args(r), p=P)
    assert state['seen']['blocked'] == [] and state['seen']['direction'] == state['seen']['wanted']


def test_blocked_sectors():
    from sheep.decide import blocked_sectors
    inc = math.radians(1)
    assert blocked_sectors(0.0, inc, [True] * 360) == []
    assert blocked_sectors(0.0, inc, [False] * 360) == [[-math.pi, math.pi]]
    free = [True] * 360
    for i in list(range(350, 360)) + list(range(0, 11)):        # blocked around straight ahead
        free[i] = False
    (a, b), = blocked_sectors(0.0, inc, free)
    assert abs(math.degrees(a) - 349.5) < 1e-6 and abs(math.degrees(b) - 370.5) < 1e-6


# ---------------------------------------------------------------- what the viewer is told
def test_report_is_plain_data_with_everything_the_viewer_needs():
    import json
    from sheep.decide import report
    state = new_state()
    lin, ang, mode, _ = decide(state, 0.0, **scan_args(dog_at(-0.8, 0.0)), p=P)
    rep = json.loads(json.dumps(report(state, lin, ang, mode, P)))   # survives JSON
    assert rep['mode'] == 'flee' and rep['linear'] == round(lin, 3)
    assert [g['why'] for g in rep['groups']] == ['possible dog']    # 2 legs seen head-on
    assert abs(rep['wanted']) < 0.1                    # dog behind: wants straight ahead
    assert rep['direction'] is not None
    # the dog's front legs are 0.56 m behind - inside look_ahead - so "behind" is blocked
    (a, b), = rep['blocked']
    assert a < math.pi < b and b - a < math.radians(70)
    assert rep['params']['flee_distance'] == P.flee_distance and 'dog_size' in rep['params']


def test_report_when_calm_has_no_directions():
    from sheep.decide import report
    state = new_state()
    lin, ang, mode, _ = decide(state, 0.0, **scan_args([float('inf')] * 360), p=P)
    rep = report(state, lin, ang, mode, P)
    assert rep['mode'] == 'calm' and rep['wanted'] is None and rep['direction'] is None
    assert report(new_state(), 0.0, 0.0, 'no scan', P)['groups'] == []


# ---------------------------------------------------------------- the pen: a narrowing
def bay_scan(depth_in, x=0.0, heading=math.pi / 2, dog=None, width=0.38, depth=0.6):
    """The scan of a sheep in sim.bay_pen's bay: depth_in m past the gate, x m off its middle
    (+ = to the right when facing in), heading pi/2 = straight in."""
    walls, _ = sim.bay_pen(width, depth)
    return sim.scan((x, 1.5 + depth_in, heading), walls, dog)


def test_in_the_narrowing_it_is_calm_and_creeps_in_even_with_the_dog_behind():
    r = bay_scan(0.15, dog=(0.0, 0.9, math.pi / 2))      # the Go2 0.75 m behind, outside
    lin, ang, mode, _ = decide(new_state(), 0.0, **scan_args(r), p=P)
    assert mode == 'pen' and 0 < lin <= P.park_speed and abs(ang) < 0.3


def test_at_the_mouth_of_the_narrowing_it_is_already_in_the_pen():
    # half of each side still looks back into the arena here
    assert decide(new_state(), 0.0, **scan_args(bay_scan(0.03)), p=P)[2] == 'pen'


def test_parks_straight_at_the_end():
    r = bay_scan(0.6 - 0.18)                              # end wall 18 cm ahead
    assert decide(new_state(), 0.0, **scan_args(r), p=P)[:3] == (0.0, 0.0, 'parked')


def test_crooked_at_the_end_it_turns_straight_first():
    r = bay_scan(0.42, heading=math.pi / 2 + 0.35)       # 20 deg to the left, end close
    lin, ang, mode, _ = decide(new_state(), 0.0, **scan_args(r), p=P)
    assert mode == 'pen' and lin == 0.0 and ang < 0      # turns right, on the spot


def test_off_the_middle_it_steers_back():
    lin, ang, mode, _ = decide(new_state(), 0.0, **scan_args(bay_scan(0.1, x=0.06)), p=P)
    assert mode == 'pen' and ang > 0                     # 6 cm right of the middle: turn left
    lin, ang, mode, _ = decide(new_state(), 0.0, **scan_args(bay_scan(0.1, x=-0.06)), p=P)
    assert mode == 'pen' and ang < 0


def test_parked_it_stays_parked_whatever_the_dog_does():
    state = new_state()
    for k, dog in enumerate([None, (0.0, 1.2, math.pi / 2), (0.3, 1.1, 2.0), (-0.2, 1.0, 1.0)]):
        assert decide(state, 0.1 * k, **scan_args(bay_scan(0.42, dog=dog)), p=P)[2] == 'parked'


def test_a_thin_gate_is_not_a_pen():
    # passing through the gate of a plain fence (sim.pen: wide space behind it), dog behind
    walls, _ = sim.pen(0.40)
    r = sim.scan((0.0, 1.5, math.pi / 2), walls, (0.0, 0.8, math.pi / 2))
    assert decide(new_state(), 0.0, **scan_args(r), p=P)[2] == 'flee'


def test_a_fence_on_one_side_and_the_dog_on_the_other_is_not_a_pen():
    walls = [((-3.0, -0.15), (3.0, -0.15))]               # fence 15 cm to the right
    r = sim.scan((0, 0, 0), walls, (-0.3, 0.6, 0.0))      # dog 0.6 m to the left, behind
    state = new_state()
    assert decide(state, 0.0, **scan_args(r), p=P)[2] == 'flee'
    assert state['seen']['pen']['in'] is False


def test_report_tells_the_viewer_about_the_pen():
    from sheep.decide import report
    state = new_state()
    lin, ang, mode, _ = decide(state, 0.0, **scan_args(bay_scan(0.2)), p=P)
    pen = report(state, lin, ang, mode, P)['pen']
    assert pen['in'] is True and 0.15 < pen['left'] < 0.22 and 0.15 < pen['right'] < 0.22
    assert abs(pen['front'] - 0.4) < 0.05 and abs(pen['axis']) < 0.1
