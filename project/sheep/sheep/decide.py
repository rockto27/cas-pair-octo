"""The sheep's decision, without ROS - so it can be tested with plain pytest.

Every tick:
  0. in the pen? Walls close on BOTH sides = the narrowing (a dead-end bay behind the gate).
     The dog does not come in there, so the sheep is calm: it ignores dogs, creeps to the end
     of the narrowing, keeping to the middle, and parks - ready for the arm. The rest only
     happens outside the pen:
  1. find_dogs:  which points in the scan are dogs? Small free-standing "leg" objects, grouped
                 into dog-sized parts: 4 legs = a confirmed dog, 2-3 legs = a possible dog
                 (a Go2 seen head-on shows only its 2 front legs), more than 4 legs close
                 together = split into dogs (e.g. the Go2 and a person's feet next to it)
  2. flee or calm: dog closer than flee_distance -> flee; further than calm_distance -> stand still
  3. pick_direction ("follow the gap"): of all directions that are free, take the one closest
     to "straight away from the dog". A gap must be wide enough for the robot - so the
     sheep slides along a fence, and goes through an opening when the opening is
     roughly away from the dog.

Angles are in the robot frame: 0 = straight ahead, +pi/2 = left. Distances in metres.
"""
import math
from dataclasses import asdict, dataclass
from itertools import combinations


@dataclass
class Params:
    flee_distance: float = 1.2    # dog closer than this -> start fleeing
    calm_distance: float = 1.6    # dog further than this -> stop fleeing (hysteresis)
    dog_range: float = 2.5        # look for legs only this far
    leg_max_width: float = 0.12   # an object narrower than this can be a leg
    leg_group: float = 0.6        # legs closer than this to each other belong to one dog
    dog_size: float = 0.6         # all legs of one dog fit within this
    dog_length: float = 0.45      # Go2: front to back legs (measured on day 1) ...
    dog_width: float = 0.25       # ... and left to right legs
    dog_fit: float = 0.06         # 4 of more legs: a dog if within this of the Go2's shape
    cluster_gap: float = 0.10     # neighbouring points further apart = different objects
    look_ahead: float = 0.6       # a ray is "free" if nothing is closer than this
    robot_half_width: float = 0.09   # TurtleBot3 Burger is ~18 cm wide
    clearance: float = 0.06       # extra space wanted on each side
    flee_speed: float = 0.15      # m/s, burger max is 0.22
    turn_speed: float = 1.5       # rad/s, max
    turn_gain: float = 2.0        # angular = turn_gain * heading error
    hold_time: float = 1.0        # dog briefly lost while fleeing: keep running this long
    # the pen: a narrowing, a dead-end bay ~35-40 cm wide, walls close on both sides
    pen_side: float = 0.25        # walls closer than this on BOTH sides = in the pen
    park_distance: float = 0.20   # in the pen: stop this far from the end (lidar blind < 0.12)
    park_speed: float = 0.05      # in the pen: creep in this slowly, m/s


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def valid(r, range_min, range_max):
    return range_min <= r <= range_max          # also drops inf and NaN


# ---------------------------------------------------------------- 0. the pen
def side_room(angle_min, angle_increment, ranges, range_min, range_max, side):
    """How far the walls are to one side (side +1: left, -1: right), in metres: the sideways
    distance r * sin(a) that a quarter of the rays 45-135 deg to that side see something
    within. Rays that see nothing count as far away. A quarter, so that the narrowing counts
    from its mouth on (half the side still looks back into the arena there), but a few odd
    rays do not: the posts of a thin gate, or a dog's thin legs - which never come within
    25 cm anyway, the dog keeps 0.6 m away."""
    lat = []
    for i, r in enumerate(ranges):
        a = side * wrap(angle_min + i * angle_increment)
        if math.radians(45) <= a <= math.radians(135):
            lat.append(r * math.sin(a) if valid(r, range_min, range_max) else math.inf)
    lat.sort()
    return lat[len(lat) // 4] if lat else math.inf


def down_the_narrowing(angle_min, angle_increment, ranges, range_min, range_max, p: Params):
    """In the pen: the way straight down the narrowing, and how far it goes.

    For directions up to 45 deg left and right, how far could the robot - its width plus
    2 cm a side - drive before touching something? Of the directions that get (nearly) as far
    as the farthest one, take the middle one: the narrowing's axis, also when the sheep stands
    crooked or off the middle. Returns (direction in rad, distance in m - inf if nothing is in
    the way within 1.5 m)."""
    half = p.robot_half_width + 0.02
    pts = []
    for i, r in enumerate(ranges):
        if valid(r, range_min, range_max) and r <= 1.5:
            a = angle_min + i * angle_increment
            pts.append((r * math.cos(a), r * math.sin(a)))
    depths = []
    for k in range(-15, 16):                              # -45 .. +45 deg in 3 deg steps
        a = math.radians(3 * k)
        c, s = math.cos(a), math.sin(a)
        far = min((x * c + y * s for x, y in pts
                   if x * c + y * s > 0 and abs(y * c - x * s) <= half), default=math.inf)
        depths.append((a, far))
    deepest = max(far for _, far in depths)
    deep = [a for a, far in depths if far >= deepest - 0.03]
    middle = (min(deep) + max(deep)) / 2
    return middle, min(depths, key=lambda d: abs(d[0] - middle))[1]


def end_wall(angle_min, angle_increment, ranges, range_min, range_max):
    """The end of the narrowing, when it is close: a straight line fitted through the rays
    within 20 deg of straight ahead and 0.4 m. The narrowing runs at right angles to it, so
    this also says which way is straight in - where the sides are too short to tell.
    Returns (the way straight in, rad; the distance to the wall, m), or None when there is
    no straight wall there."""
    pts = []
    for i, r in enumerate(ranges):
        a = wrap(angle_min + i * angle_increment)
        if abs(a) <= math.radians(20) and valid(r, range_min, range_max) and r <= 0.4:
            pts.append((r * math.cos(a), r * math.sin(a)))
    if len(pts) < 8:
        return None
    # least squares x = c + m * y: the wall runs across, from right to left
    mx = sum(x for x, _ in pts) / len(pts)
    my = sum(y for _, y in pts) / len(pts)
    syy = sum((y - my) ** 2 for _, y in pts)
    if syy < 1e-6:
        return None
    m = sum((y - my) * (x - mx) for x, y in pts) / syy
    c = mx - m * my
    if max(abs(x - (c + m * y)) for x, y in pts) > 0.02:      # not one straight wall
        return None
    return -math.atan(m), abs(c) / math.sqrt(1 + m * m)


# ---------------------------------------------------------------- 1. the dog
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
    """(x, y) of the nearest dog (confirmed or possible), or None."""
    dogs = find_dogs(angle_min, angle_increment, ranges, range_min, range_max, p)
    if not dogs:
        return None
    return min((centre(g) for g in dogs), key=lambda d: math.hypot(*d))


def centre(legs):
    return sum(q[0] for q in legs) / len(legs), sum(q[1] for q in legs) / len(legs)


def find_legs(angle_min, angle_increment, ranges, range_min, range_max, p: Params):
    """Every leg the sheep sees: the centre (x, y) of each small object (narrower than
    leg_max_width) that stands free, within dog_range."""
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
    return legs


DOG_KINDS = ('dog', 'possible dog')


def find_dogs(angle_min, angle_increment, ranges, range_min, range_max, p: Params):
    """Every dog, confirmed (4 legs) or possible (2-3 legs): a list of dogs, each a list of
    leg positions (x, y).

    Anything leg-like counts - the Go2, a second dog, a person's feet, a chair. The sheep
    cannot tell them apart from one scan, so it treats them all as danger - possible dogs
    too: the Go2 coming straight at the sheep shows only its 2 front legs.
    """
    return [g for g, why in leg_groups(angle_min, angle_increment, ranges, range_min, range_max, p)
            if why in DOG_KINDS]


def diameter(legs):
    """Largest distance between two of the legs."""
    return max((math.dist(a, b) for a in legs for b in legs), default=0.0)


def dog_likeness(legs, p: Params):
    """How far some legs are from standing on the corners of a Go2's footprint, a
    dog_length x dog_width rectangle: the typical error in metres (0 = exactly). Compares the
    distances between the legs with the rectangle's: for 4 legs two short sides, two long
    sides and two diagonals; for 3 legs one of each; for 2 legs whichever fits best."""
    d = sorted(math.dist(a, b) for i, a in enumerate(legs) for b in legs[i + 1:])
    w, l = p.dog_width, p.dog_length
    diag = math.hypot(w, l)
    if len(legs) == 2:
        return min(abs(d[0] - t) for t in (w, l, diag))
    template = [w, l, diag] if len(legs) == 3 else [w, w, l, l, diag, diag]
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(d, template)) / len(template))


def split_group(legs, p: Params):
    """Split a group of legs into dog-sized parts (all legs of a part within dog_size).

    First the confirmed dogs: 4 legs that stand on the corners of a Go2's 45 x 25 cm
    footprint (within dog_fit), the most dog-like first - a person's feet next to the dog do
    not. Then the rest, in parts of 3, then 2 legs that fit (possible dogs), most dog-like
    first. What is left are single legs. So 6 legs - the Go2 with a person standing next to
    it - become the dog and a possible dog (the feet); 5 legs - the Go2 showing only 3 legs,
    and the feet - two possible dogs; 8 legs - two dogs side by side - two dogs. A group of
    exactly 4 legs is a confirmed dog whatever its shape.
    """
    n = len(legs)
    size = p.dog_size
    # every leg's neighbours within dog_size with a higher number, nearest first (at most 10,
    # so that a long row of legs cannot make this slow): each part is found once, from its
    # lowest-numbered leg
    near = [sorted((j for j in range(i + 1, n) if math.dist(legs[i], legs[j]) <= size),
                   key=lambda j, i=i: math.dist(legs[i], legs[j]))[:10] for i in range(n)]
    left = set(range(n))
    parts = []
    for k in (4, 3, 2):
        candidates = []
        for i in sorted(left):
            for rest in combinations([j for j in near[i] if j in left], k - 1):
                part = (i,) + rest
                pts = [legs[j] for j in part]
                if diameter(pts) > size:
                    continue
                fit = dog_likeness(pts, p)
                if k == 4 and n > 4 and fit > p.dog_fit:    # 4 legs, but not a Go2's
                    continue
                candidates.append((fit, sorted(part)))
        for _, part in sorted(candidates):          # most dog-like first; skip used legs
            if all(j in left for j in part):
                parts.append([legs[j] for j in part])
                left -= set(part)
    return parts + [[legs[j]] for j in sorted(left)]


def leg_groups(angle_min, angle_increment, ranges, range_min, range_max, p: Params):
    """Every dog-sized group of legs, with the sheep's verdict.

    Legs closer than leg_group to each other form a group; a group bigger than one dog is
    split into dog-sized parts (split_group). A list of (legs, why): legs is a list of (x, y);
    why is 'dog' (4 legs: a confirmed dog), 'possible dog' (2-3 legs), or why it is not a
    dog: '1 leg' or 'around me' (legs on both sides of the sheep).
    """
    legs = find_legs(angle_min, angle_increment, ranges, range_min, range_max, p)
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
    out = []
    for g in groups.values():
        for part in split_group(g, p):
            if len(part) < 2:
                why = '1 leg'
            else:
                # legs on opposite sides of the sheep (it stands between chair legs or between
                # someone's feet) are not one dog: its centre would be on top of the sheep
                bearings = [math.atan2(y, x) for x, y in part]
                spread = max(abs(wrap(a - b)) for a in bearings for b in bearings)
                if spread > math.radians(90):
                    why = 'around me'
                else:
                    why = 'dog' if len(part) == 4 else 'possible dog'
            out.append((part, why))
    return out


# ---------------------------------------------------------------- 3. the gap
def free_rays(angle_increment, ranges, range_min, range_max, p: Params):
    """For every ray: True if the robot could drive that way.

    A direction is free if the robot - a body robot_half_width + clearance wide - could drive
    that way for look_ahead metres without touching anything. So every point closer than
    look_ahead blocks a fan of directions around it ("inflated obstacles"): a wide fan when
    the point is close, a narrow one when it is far. What is left are gaps the robot fits
    through. Invalid rays (nothing seen) count as free. Anything further than look_ahead
    blocks nothing - a fence 1 m away does not change the direction yet.
    """
    n = len(ranges)
    body = p.robot_half_width + p.clearance
    # each close point blocks the rays i-k .. i+k. Only mark where a fan starts (+1) and where
    # it ends (-1), then add up once round the circle: a ray is free where the sum is 0.
    # (Same result as marking every ray of every fan, but cheap on the robot's Pi.)
    change = [0] * (n + 1)
    for i, r in enumerate(ranges):
        if not valid(r, range_min, range_max) or r > p.look_ahead:
            continue
        # directions within `half` of this point would bring the body within reach of it;
        # a point beside the robot (90 deg) never blocks driving straight past it
        half = math.asin(body / r) if r > body else math.pi / 2 - 1e-6
        k = int(half / angle_increment)
        if 2 * k + 1 >= n:
            return [False] * n
        lo, hi = (i - k) % n, (i + k) % n
        if lo <= hi:
            change[lo] += 1
            change[hi + 1] -= 1
        else:                                   # the fan wraps round the end of the list
            change[lo] += 1
            change[n] -= 1
            change[0] += 1
            change[hi + 1] -= 1
    free, depth = [], 0
    for j in range(n):
        depth += change[j]
        free.append(depth == 0)
    return free


def blocked_sectors(angle_min, angle_increment, free):
    """The blocked directions as [from, to] angles (rad, from < to, may pass pi), for the viewer."""
    n = len(free)
    if all(free):
        return []
    if not any(free):
        return [[-math.pi, math.pi]]
    start = free.index(True)          # begin at a free ray, so no blocked run wraps around
    out, run = [], None
    for k in range(1, n + 1):
        i = start + k                 # not wrapped, so the angles keep growing
        if not free[i % n]:
            run = [i, i] if run is None else [run[0], i]
        elif run is not None:
            out.append(run)
            run = None
    if run is not None:
        out.append(run)
    return [[angle_min + (a - 0.5) * angle_increment, angle_min + (b + 0.5) * angle_increment]
            for a, b in out]


def pick_direction(angle_min, angle_increment, ranges, range_min, range_max, wanted, p: Params,
                   free=None):
    """Free direction closest to `wanted` (rad), or None if boxed in. Free: see free_rays()."""
    n = len(ranges)
    if free is None:
        free = free_rays(angle_increment, ranges, range_min, range_max, p)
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
def new_state():
    return {'fleeing': False, 'last_threat': None, 'away': None, 'last_cmd': None,
            'in_pen': False}


def decide(state, now, angle_min, angle_increment, ranges, range_min, range_max, p: Params):
    """One tick. state: from new_state(), kept between ticks.

    Returns (linear, angular, mode, dog) - mode is 'calm', 'flee', 'boxed in', 'pen' (in the
    narrowing, creeping in) or 'parked' (at its end); dog is the nearest dog's centre (x, y)
    in the robot frame, or None.

    - In the pen (walls closer than pen_side on both sides; to leave, 10 cm more): calm. No
      fleeing - the dog stays outside. Creep at park_speed straight down the narrowing
      (down_the_narrowing; close to its end, square to the end wall: end_wall), and park
      park_distance before the end - turning on the spot first if it stands crooked, so that
      it parks straight.
    - Flee from ALL leg groups closer than calm_distance at once (two dogs, a person's feet):
      each pushes the sheep away, nearer ones harder. No jumping between "which dog".
    - Start fleeing when anything is closer than flee_distance. Calm down only after
      hold_time seconds with nothing closer than calm_distance - a dog that flickers out of
      one scan, or a far chair, does not end the flight.
    - The flee direction is smoothed over a few ticks, so it does not jump with every scan.
    """
    groups = leg_groups(angle_min, angle_increment, ranges, range_min, range_max, p)
    dogs = [g for g, why in groups if why in DOG_KINDS]      # confirmed and possible dogs
    dog = min((centre(g) for g in dogs), key=lambda d: math.hypot(*d)) if dogs else None
    free = free_rays(angle_increment, ranges, range_min, range_max, p)
    # what the sheep saw and wants this tick - only for report() / the viewer
    state['seen'] = {'groups': groups, 'wanted': None, 'direction': None,
                     'blocked': blocked_sectors(angle_min, angle_increment, free)}

    # 0. in the pen? walls close on both sides: the narrowing. Calm - creep in and park
    left = side_room(angle_min, angle_increment, ranges, range_min, range_max, +1)
    right = side_room(angle_min, angle_increment, ranges, range_min, range_max, -1)
    limit = p.pen_side + (0.10 if state['in_pen'] else 0.0)     # leave only when clearly out
    state['in_pen'] = left <= limit and right <= limit
    axis, front = down_the_narrowing(angle_min, angle_increment, ranges, range_min, range_max, p)
    wall = end_wall(angle_min, angle_increment, ranges, range_min, range_max)
    if wall is not None and wall[1] <= 0.35:        # close to the end: line up with the end wall
        axis, front = wall
    state['seen']['pen'] = {'left': left, 'right': right, 'front': front, 'axis': axis,
                            'in': state['in_pen']}
    if state['in_pen']:
        state.update(fleeing=False, away=None, last_threat=None)
        angular = max(-p.turn_speed, min(p.turn_speed, p.turn_gain * axis))
        if front <= p.park_distance:
            if abs(axis) <= math.radians(8):                    # at the end, and straight
                state['last_cmd'] = (0.0, now)
                return 0.0, 0.0, 'parked', dog
            state['last_cmd'] = (angular, now)                  # at the end, crooked: turn
            return 0.0, angular, 'pen', dog
        linear = p.park_speed * math.cos(axis) ** 2             # slower while turning
        state['last_cmd'] = (angular, now)
        return linear, angular, 'pen', dog

    # the sheep turned since the last tick: the remembered direction turns with it
    if state['away'] is not None and state['last_cmd'] is not None:
        ang, t = state['last_cmd']
        state['away'] = wrap(state['away'] - ang * (now - t))

    # push from every leg of every group within calm_distance, 1/distance weighted
    push_x = push_y = 0.0
    nearest = None
    for g in dogs:
        cx, cy = centre(g)
        d = math.hypot(cx, cy)
        nearest = d if nearest is None else min(nearest, d)
        if d < p.calm_distance:
            push_x -= cx / (d * d)
            push_y -= cy / (d * d)

    if nearest is not None and nearest < p.flee_distance:
        state['fleeing'] = True
    if nearest is not None and nearest < p.calm_distance:
        state['last_threat'] = now
    if state['fleeing'] and (state['last_threat'] is None or now - state['last_threat'] > p.hold_time):
        state['fleeing'] = False
        state['away'] = None

    if not state['fleeing']:
        state['last_cmd'] = (0.0, now)
        return 0.0, 0.0, 'calm', dog

    if push_x or push_y:
        new = math.atan2(push_y, push_x)
        if state['away'] is None:
            state['away'] = new
        else:   # smooth: move 40% of the way towards the new direction each tick
            state['away'] = wrap(state['away'] + 0.4 * wrap(new - state['away']))
    elif state['away'] is None:
        state['away'] = 0.0          # threat just out of sight: keep running the way we face
    wanted = state['away']

    direction = pick_direction(angle_min, angle_increment, ranges, range_min, range_max, wanted, p,
                               free=free)
    state['seen'].update(wanted=wanted, direction=direction)
    if direction is None:                                       # boxed in: turn, don't drive
        angular = math.copysign(p.turn_speed, wrap(wanted) or 1.0)
        state['last_cmd'] = (angular, now)
        return 0.0, angular, 'boxed in', dog

    angular = max(-p.turn_speed, min(p.turn_speed, p.turn_gain * direction))
    # drive only when roughly facing the chosen direction; slow down while turning
    linear = p.flee_speed * max(0.0, math.cos(direction)) ** 2 if abs(direction) < math.radians(60) else 0.0
    state['last_cmd'] = (angular, now)
    return linear, angular, 'flee', dog


# ---------------------------------------------------------------- for the viewer
def report(state, linear, angular, mode, p: Params):
    """The last tick as plain data, ready for JSON: what the sheep saw, wants and does, and
    with which parameters. The node publishes it on /sheep/debug; tools/scan_viewer.py draws it.

    groups:    every leg group, {'legs': [[x, y], ...], 'why': 'dog' (4 legs), 'possible dog'
               (2-3 legs), or why it is not a dog: '1 leg', 'around me'}
    wanted:    direction straight away from the dogs (rad, robot frame), None when calm
    direction: the free direction it turns to, None when calm or boxed in
    blocked:   directions it cannot drive (something closer than look_ahead), [[from, to], ...]
    pen:       the narrowing check: {'left', 'right': wall distances to each side (m, None =
               far), 'axis': the way down the narrowing (rad), 'front': how far it goes (m,
               None = open), 'in': True when in the pen}
    """
    seen = state.get('seen') or {}

    def r3(v):
        return None if v is None or math.isinf(v) else round(float(v), 3)
    pen = seen.get('pen')
    return {
        'mode': mode,
        'linear': r3(linear),
        'angular': r3(angular),
        'groups': [{'legs': [[r3(x), r3(y)] for x, y in g], 'why': why}
                   for g, why in seen.get('groups', [])],
        'wanted': r3(seen.get('wanted')),
        'direction': r3(seen.get('direction')),
        'blocked': [[r3(a), r3(b)] for a, b in seen.get('blocked', [])],
        'pen': None if pen is None else {'left': r3(pen['left']), 'right': r3(pen['right']),
                                         'front': r3(pen['front']), 'axis': r3(pen['axis']),
                                         'in': pen['in']},
        'params': asdict(p),
    }
