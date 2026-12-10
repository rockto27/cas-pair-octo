"""The sheep's decision, without ROS - so it can be tested with plain pytest.

Three steps, every tick:
  1. find_dog:   which points in the scan are the dog? (2-4 small "leg" objects close together)
  2. flee or calm: dog closer than flee_distance -> flee; further than calm_distance -> stand still
  3. pick_direction ("follow the gap"): of all directions that are free, take the one closest
     to "straight away from the dog". A gap must be wide enough for the robot - so the
     sheep slides along a fence, and goes through an opening when the opening is
     roughly away from the dog.

Angles are in the robot frame: 0 = straight ahead, +pi/2 = left. Distances in metres.
"""
import math
from dataclasses import dataclass


@dataclass
class Params:
    flee_distance: float = 1.2    # dog closer than this -> start fleeing
    calm_distance: float = 1.6    # dog further than this -> stop fleeing (hysteresis)
    dog_range: float = 2.5        # look for legs only this far
    leg_max_width: float = 0.12   # an object narrower than this can be a leg
    leg_group: float = 0.6        # legs closer than this to each other belong to one dog
    cluster_gap: float = 0.10     # neighbouring points further apart = different objects
    look_ahead: float = 0.6       # a ray is "free" if nothing is closer than this
    robot_half_width: float = 0.09   # TurtleBot3 Burger is ~18 cm wide
    clearance: float = 0.03       # extra space wanted on each side
    flee_speed: float = 0.15      # m/s, burger max is 0.22
    turn_speed: float = 1.5       # rad/s, max
    turn_gain: float = 2.0        # angular = turn_gain * heading error
    hold_time: float = 1.0        # dog briefly lost while fleeing: keep running this long


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


# ---------------------------------------------------------------- 1. the dog
def valid(r, range_min, range_max):
    return range_min <= r <= range_max          # also drops inf and NaN


def clusters(angle_min, angle_increment, ranges, range_min, range_max, gap):
    """Group neighbouring valid points into objects.

    Each object: (indices, points) - the ray indices and the (x, y) points it is made of.
    """
    groups, idx, cur, last = [], [], [], None
    for i, r in enumerate(ranges):
        if not valid(r, range_min, range_max):
            continue
        a = angle_min + i * angle_increment
        p = (r * math.cos(a), r * math.sin(a))
        if cur and math.dist(p, last) > gap:
            groups.append((idx, cur))
            idx, cur = [], []
        idx.append(i)
        cur.append(p)
        last = p
    if cur:
        groups.append((idx, cur))
    # the scan is a circle: first and last object may be one
    if len(groups) > 1 and math.dist(groups[0][1][0], groups[-1][1][-1]) <= gap:
        li, lp = groups.pop()
        groups[0] = (li + groups[0][0], lp + groups[0][1])
    return groups


def stands_free(idx, pts, ranges, range_min, range_max, margin=0.10):
    """True if the rays just left and right of the object see something clearly further away
    (or nothing). A leg stands free. A point of a fence seen at a flat angle does not - the
    fence goes on right next to it - so this stops a sparse fence from looking like legs."""
    n = len(ranges)
    r_obj = sum(math.hypot(*q) for q in pts) / len(pts)
    for j in ((idx[0] - 1) % n, (idx[-1] + 1) % n):
        r = ranges[j]
        if valid(r, range_min, range_max) and r < r_obj + margin:
            return False
    return True


def find_dog(angle_min, angle_increment, ranges, range_min, range_max, p: Params):
    """(x, y) of the nearest group of 2-4 legs, or None."""
    legs = []
    for idx, c in clusters(angle_min, angle_increment, ranges, range_min, range_max, p.cluster_gap):
        if math.dist(c[0], c[-1]) > p.leg_max_width:
            continue
        if not stands_free(idx, c, ranges, range_min, range_max):
            continue
        x = sum(q[0] for q in c) / len(c)
        y = sum(q[1] for q in c) / len(c)
        if math.hypot(x, y) <= p.dog_range:
            legs.append((x, y))
    # group legs that are close to each other (union-find)
    parent = list(range(len(legs)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for i in range(len(legs)):
        for j in range(i + 1, len(legs)):
            if math.dist(legs[i], legs[j]) <= p.leg_group:
                parent[root(i)] = root(j)
    groups = {}
    for i, leg in enumerate(legs):
        groups.setdefault(root(i), []).append(leg)
    dogs = []
    for g in groups.values():
        if 2 <= len(g) <= 4:
            dogs.append((sum(q[0] for q in g) / len(g), sum(q[1] for q in g) / len(g)))
    if not dogs:
        return None
    return min(dogs, key=lambda d: math.hypot(*d))


# ---------------------------------------------------------------- 3. the gap
def pick_direction(angle_min, angle_increment, ranges, range_min, range_max, wanted, p: Params):
    """Free direction closest to `wanted` (rad), or None if boxed in.

    A direction is free if the robot - a body robot_half_width + clearance wide - could drive
    that way for look_ahead metres without touching anything. So every point closer than
    look_ahead blocks a fan of directions around it ("inflated obstacles"): a wide fan when
    the point is close, a narrow one when it is far. What is left are gaps the robot fits
    through. Invalid rays (nothing seen) count as free.
    """
    n = len(ranges)
    body = p.robot_half_width + p.clearance
    free = [True] * n
    for i, r in enumerate(ranges):
        if not valid(r, range_min, range_max) or r > p.look_ahead:
            continue
        # directions within `half` of this point would bring the body within reach of it;
        # a point beside the robot (90 deg) never blocks driving straight past it
        half = math.asin(body / r) if r > body else math.pi / 2 - 1e-6
        k = int(half / angle_increment)
        for j in range(i - k, i + k + 1):
            free[j % n] = False
    if all(free):
        return wrap(wanted)
    if not any(free):
        return None
    # start at a blocked ray so that no free sector wraps around the end of the list
    start = free.index(False)
    sectors, run = [], None
    for k in range(1, n + 1):
        i = (start + k) % n
        if free[i]:
            run = [i, 1] if run is None else [run[0], run[1] + 1]
        elif run is not None:
            sectors.append(run)
            run = None
    if run is not None:
        sectors.append(run)

    best, best_cost = None, None
    for first, count in sectors:
        span = count * angle_increment
        a0 = angle_min + (first - 0.5) * angle_increment     # sector edge
        lo, hi = 0.5 * angle_increment, span - 0.5 * angle_increment   # first / last free ray
        off = (wanted - a0) % (2 * math.pi)                  # wanted, measured from the edge
        if lo > hi:
            choice = span / 2
        elif lo <= off <= hi:
            choice = off
        else:                                                # closest allowed edge
            d_lo = min(abs(off - lo), 2 * math.pi - abs(off - lo))
            d_hi = min(abs(off - hi), 2 * math.pi - abs(off - hi))
            choice = lo if d_lo <= d_hi else hi
        direction = wrap(a0 + choice)
        cost = abs(wrap(direction - wanted))
        if best_cost is None or cost < best_cost:
            best, best_cost = direction, cost
    return best


# ---------------------------------------------------------------- 2. flee or calm
def decide(state, now, angle_min, angle_increment, ranges, range_min, range_max, p: Params):
    """One tick. state: dict with 'fleeing' (bool) and 'last_seen' (time or None).

    Returns (linear, angular, mode, dog) - mode is 'calm', 'flee', 'flee (dog lost)' or
    'boxed in'; dog is (x, y) in the robot frame or None.
    """
    dog = find_dog(angle_min, angle_increment, ranges, range_min, range_max, p)
    if dog is not None:
        dist = math.hypot(*dog)
        if dist < p.flee_distance:
            state['fleeing'] = True
        elif dist > p.calm_distance:
            state['fleeing'] = False
        if state['fleeing']:
            state['last_seen'] = now
    elif state['fleeing'] and (state['last_seen'] is None or now - state['last_seen'] > p.hold_time):
        state['fleeing'] = False

    if not state['fleeing']:
        return 0.0, 0.0, 'calm', dog

    if dog is not None:
        wanted, mode = math.atan2(-dog[1], -dog[0]), 'flee'     # straight away from the dog
    else:
        wanted, mode = 0.0, 'flee (dog lost)'                   # keep running the way we go
    direction = pick_direction(angle_min, angle_increment, ranges, range_min, range_max, wanted, p)
    if direction is None:                                       # boxed in: turn, don't drive
        return 0.0, math.copysign(p.turn_speed, wrap(wanted) or 1.0), 'boxed in', dog

    angular = max(-p.turn_speed, min(p.turn_speed, p.turn_gain * direction))
    # drive only when roughly facing the chosen direction; slow down while turning
    linear = p.flee_speed * max(0.0, math.cos(direction)) ** 2 if abs(direction) < math.radians(60) else 0.0
    return linear, angular, mode, dog
