"""A tiny 2D world for testing the sheep without a robot: fences, a dog, a fake lidar.

Not ROS, not Gazebo - just geometry. Used by test_sim.py, and by plot_sim.py to draw a run.
"""
import math

from sheep.decide import Params, decide, new_state

INF = float('inf')
LEG_R = 0.03                     # Go2 leg ~ 6 cm thick
LEGS = [(0.22, 0.12), (0.22, -0.12), (-0.22, 0.12), (-0.22, -0.12)]   # in the dog's frame
SHEEP_R = 0.09


def pen(opening=0.40, size=3.0):
    """Square fence, size x size, centred on 0, with an opening in the top wall (y = +size/2).
    Behind the opening a small outer pen, so the sheep has somewhere to go."""
    h, o = size / 2, opening / 2
    walls = [((-h, -h), (h, -h)), ((h, -h), (h, h)), ((-h, h), (-h, -h)),   # bottom, right, left
             ((-h, h), (-o, h)), ((o, h), (h, h)),                         # top, with the gap
             ((-h, h), (-h, h + 1.0)), ((h, h), (h, h + 1.0)), ((-h, h + 1.0), (h, h + 1.0))]
    goal = (0.0, h + 0.3)
    return walls, goal


def bay_pen(width=0.38, depth=0.6, size=3.0):
    """The project's pen: the size x size arena, and behind a gate in its top fence a
    narrowing - a dead-end bay `width` wide and `depth` deep, where the sheep parks for the
    arm. The dog stays in the arena."""
    h, w = size / 2, width / 2
    walls = [((-h, -h), (h, -h)), ((h, -h), (h, h)), ((-h, h), (-h, -h)),   # bottom, right, left
             ((-h, h), (-w, h)), ((w, h), (h, h)),                         # top, with the gate
             ((-w, h), (-w, h + depth)), ((w, h), (w, h + depth)),          # the bay's sides
             ((-w, h + depth), (w, h + depth))]                             # and its end
    goal = (0.0, h + 0.3)
    return walls, goal


def ray_segment(ox, oy, dx, dy, a, b):
    (x1, y1), (x2, y2) = a, b
    ex, ey = x2 - x1, y2 - y1
    den = dx * ey - dy * ex
    if abs(den) < 1e-12:
        return INF
    t = ((x1 - ox) * ey - (y1 - oy) * ex) / den
    u = ((x1 - ox) * dy - (y1 - oy) * dx) / den
    return t if t > 0 and 0 <= u <= 1 else INF


def ray_circle(ox, oy, dx, dy, cx, cy, r):
    fx, fy = ox - cx, oy - cy
    b = fx * dx + fy * dy
    c = fx * fx + fy * fy - r * r
    disc = b * b - c
    if disc < 0:
        return INF
    t = -b - math.sqrt(disc)
    return t if t > 0 else INF


def legs_world(dog):
    x, y, th = dog
    c, s = math.cos(th), math.sin(th)
    return [(x + c * lx - s * ly, y + s * lx + c * ly) for lx, ly in LEGS]


def scan(sheep, walls, dog, n=360):
    """Fake LDS: 360 rays from angle 0, 1 deg apart, robot frame, inf = nothing seen."""
    x, y, th = sheep
    legs = legs_world(dog) if dog else []
    ranges = []
    for i in range(n):
        a = th + 2 * math.pi * i / n
        dx, dy = math.cos(a), math.sin(a)
        r = min([ray_segment(x, y, dx, dy, *w) for w in walls] +
                [ray_circle(x, y, dx, dy, lx, ly, LEG_R) for lx, ly in legs] + [INF])
        ranges.append(r if 0.12 <= r <= 3.5 else INF)
    return ranges


def dist_to_segment(p, a, b):
    (px, py), (x1, y1), (x2, y2) = p, a, b
    ex, ey = x2 - x1, y2 - y1
    t = max(0.0, min(1.0, ((px - x1) * ex + (py - y1) * ey) / (ex * ex + ey * ey)))
    return math.hypot(px - (x1 + t * ex), py - (y1 + t * ey))


def dog_step(dx, dy, sheep, goal, behind, dog_speed, dt):
    """The herding rule: the dog walks towards the point `behind` m from the sheep, on the far
    side from the goal, never closer than 0.6 m to the sheep, and never out of the arena
    (it keeps 0.3 m inside the fence - it does not come into the pen). Returns its new pose."""
    sx, sy, _ = sheep
    gx, gy = goal
    vx, vy = sx - gx, sy - gy
    n = math.hypot(vx, vy) or 1.0
    tx, ty = sx + behind * vx / n, sy + behind * vy / n
    h = 1.5 - 0.3
    tx, ty = max(-h, min(h, tx)), max(-h, min(h, ty))
    ex, ey = tx - dx, ty - dy
    step = min(dog_speed * dt, math.hypot(ex, ey))
    if math.hypot(ex, ey) > 1e-6:
        nx, ny = dx + step * ex / math.hypot(ex, ey), dy + step * ey / math.hypot(ex, ey)
        if math.hypot(nx - sx, ny - sy) >= 0.6:          # dog never pushes closer than 0.6 m
            dx, dy = nx, ny
    return dx, dy, math.atan2(sy - dy, sx - dx)          # dog faces the sheep


def run(sheep, dog_xy, opening=0.40, behind=0.8, dog_speed=0.25, seconds=90, dt=0.1,
        params=None):
    """Herding run. The dog walks to the point `behind` m from the sheep, on the far side
    from the goal (the herding rule), never closer than 0.6 m. Returns a dict with the result
    and the path."""
    p = params or Params()
    walls, goal = pen(opening)
    state = new_state()
    dx, dy = dog_xy
    path, dog_path, modes = [], [], []
    for k in range(int(seconds / dt)):
        sx, sy, sth = sheep
        dog = dog_step(dx, dy, sheep, goal, behind, dog_speed, dt)
        dx, dy = dog[0], dog[1]
        # --- sheep
        r = scan(sheep, walls, dog)
        lin, ang, mode, _ = decide(state, k * dt, 0.0, math.radians(1), r, 0.12, 3.5, p)
        sth += ang * dt
        sx += lin * math.cos(sth) * dt
        sy += lin * math.sin(sth) * dt
        sheep = (sx, sy, sth)
        path.append((sx, sy))
        dog_path.append((dx, dy))
        modes.append(mode)
        if min(dist_to_segment((sx, sy), *w) for w in walls) < SHEEP_R:
            return dict(result='crashed', time=k * dt, path=path, dog_path=dog_path, modes=modes)
        if sy > goal[1]:
            return dict(result='through', time=k * dt, path=path, dog_path=dog_path, modes=modes)
    return dict(result='timeout', time=seconds, path=path, dog_path=dog_path, modes=modes)


def run_bay(sheep, dog_xy, width=0.38, depth=0.6, behind=0.8, dog_speed=0.25, seconds=120,
            dt=0.1, params=None):
    """Herding into the bay (bay_pen): done when the sheep has parked. Returns a dict: result
    'parked' / 'crashed' / 'timeout', time, path, dog_path, modes, and pose - where it parked
    (x, y, heading)."""
    p = params or Params()
    walls, goal = bay_pen(width, depth)
    state = new_state()
    dx, dy = dog_xy
    path, dog_path, modes = [], [], []
    for k in range(int(seconds / dt)):
        sx, sy, sth = sheep
        dog = dog_step(dx, dy, sheep, goal, behind, dog_speed, dt)
        dx, dy = dog[0], dog[1]
        r = scan(sheep, walls, dog)
        lin, ang, mode, _ = decide(state, k * dt, 0.0, math.radians(1), r, 0.12, 3.5, p)
        path.append((sx, sy))
        dog_path.append((dx, dy))
        modes.append(mode)
        if mode == 'parked':
            return dict(result='parked', time=k * dt, path=path, dog_path=dog_path,
                        modes=modes, pose=sheep)
        sth += ang * dt
        sx += lin * math.cos(sth) * dt
        sy += lin * math.sin(sth) * dt
        sheep = (sx, sy, sth)
        if min(dist_to_segment((sx, sy), *w) for w in walls) < SHEEP_R:
            return dict(result='crashed', time=k * dt, path=path, dog_path=dog_path,
                        modes=modes, pose=sheep)
    return dict(result='timeout', time=seconds, path=path, dog_path=dog_path, modes=modes,
                pose=sheep)
