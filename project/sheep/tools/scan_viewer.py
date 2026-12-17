#!/usr/bin/env python3
"""
scan_viewer.py - runs ON YOUR LAPTOP. Live view of the TurtleBot's lidar and of what the sheep
makes of it: where it thinks the dogs are, which way it flees, whether it is in the pen, its
mode and its parameters.

Two views, side by side:
  ROBOT VIEW  the robot stays in the middle, facing up; the world turns around it. This is
              what the sheep itself works with: every angle is measured from its front, so
              once it has turned to flee, WANTED and CHOSEN both point straight up.
  WORLD VIEW  a fixed frame (the robot's odometry, or the 2D sim): fences stay put, the robot
              moves and turns, the line behind it is its path.

In the pictures:
  grey dots       everything the lidar sees
  dog shape       a dog, numbered from the nearest (details in the panel). Solid, "1":
                  confirmed (4 legs). Dashed, "2?": possible (2-3 legs - the Go2 seen
                  head-on shows only its 2 front legs). Red: closer than flee_distance,
                  orange: closer than calm_distance, grey: further away - or ignored, in the
                  pen. Red dots: the legs the lidar really saw
  pink dots       single legs (a chair leg, a foot): not a dog
  dotted line     a dog that pushes the sheep away (closer than calm_distance)
  blue dashed     WANTED: straight away from the dogs - nearer dogs push harder
  green arrow     CHOSEN: the free direction it really turns to
  red fan         blocked: something closer than look_ahead that way. Only then does CHOSEN
                  differ from WANTED - a fence further away changes nothing yet
  teal walls      IN THE PEN: the narrowing's walls, close on both sides. The sheep is calm
                  there (the dog stays outside), creeps in along the teal arrow and parks at
                  the dashed outline "P", park_distance before the end
  rings           flee_distance (red), calm_distance (green), look_ahead (pink)
  right panel     mode, dogs, pen, speed command, parameters

Where the sheep's view comes from:
  - sheep node running on the robot: the robot's own decision (/sheep/debug), with the
    parameters it really runs with
  - sheep node not running: a PREVIEW, worked out on the laptop with the same code
    (sheep/decide.py). The robot does not move - a safe way to check dog and pen detection.

Usage (PowerShell, laptop on the ZHAW wifi, in this folder):
    python scan_viewer.py burger1                       # real robot (asks for the cas password)
    python scan_viewer.py burger1 flee_distance:=1.0    # preview with other parameters
    python scan_viewer.py --fake                        # no robot: 2D sim, the dog herds the
                                                        # sheep into the pen, where it parks
    python scan_viewer.py --fake 2                      # ... and a second dog walks in circles
    python scan_viewer.py --fake person                 # ... and a person walks next to the dog
Close the window to stop.

On the robot it starts ~/octo/src/cas-pair-octo/project/sheep/tools/scan_stream.py (comes
with git pull), or, if that is missing, ~/scan_stream.py. The world view needs /odom.
"""
import json
import math
import os
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import fields

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import to_rgba
from matplotlib.patches import Polygon, Wedge

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))           # sheep/decide.py: the sheep's own code
sys.path.insert(0, os.path.join(HERE, '..', 'test'))   # sim.py: the 2D world, for --fake
from sheep.decide import DOG_KINDS, Params, centre, decide, new_state, report, wrap  # noqa: E402
import sim                                                                           # noqa: E402

VIEW = 3.0                         # metres shown around the robot
STALE = 1.0                        # no /sheep/debug for this long (s) = sheep node not running
WORLD_BOX = (-1.8, 1.8, -1.8, 2.4)   # --fake world view: the arena and the pen behind its gate
REMOTE = ("bash -ic 'f=~/octo/src/cas-pair-octo/project/sheep/tools/scan_stream.py; "
          "[ -f \"$f\" ] || f=~/scan_stream.py; echo \"streamer: $f\"; python3 -u \"$f\"'")

RED, ORANGE, GREY, PINK = '#d62728', '#ff7f0e', '#8c8c8c', '#f4a6b0'
WANTED, CHOSEN, LOOK, ROBOT, TEAL = '#1f77b4', '#2ca02c', '#e377c2', '#4a7cff', '#138d90'
MODE_COLOR = {'calm': '#2e9e44', 'flee': RED, 'boxed in': '#8e44ad', 'no scan': GREY,
              'pen': TEAL, 'parked': '#0b5c5e'}
MODE_TEXT = {'calm': 'no dog close: standing still',
             'flee': 'running away from the dogs',
             'boxed in': 'no free way: turning on the spot',
             'pen': 'in the narrowing: calm, creeping in',
             'parked': 'at the end of the narrowing: ready for the arm',
             'no scan': 'no lidar data: stopped'}
BACK = dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.8)   # behind labels
NAMES = [f.name for f in fields(Params)]
ABOUT = {   # what each parameter does, for the panel
    'flee_distance': 'start fleeing, m',
    'calm_distance': 'calm down beyond, m',
    'dog_range': 'look for legs up to, m',
    'leg_max_width': 'a leg is narrower, m',
    'leg_group': 'legs of one group within, m',
    'dog_size': "one dog's legs within, m",
    'dog_length': 'Go2 legs front-back, m',
    'dog_width': 'Go2 legs left-right, m',
    'dog_fit': 'Go2 shape tolerance, m',
    'cluster_gap': 'new object after gap, m',
    'look_ahead': 'blocked if closer than, m',
    'robot_half_width': 'half the robot, m',
    'clearance': 'extra space a side, m',
    'flee_speed': 'top speed, m/s',
    'turn_speed': 'top turn rate, rad/s',
    'turn_gain': 'turn rate per rad off',
    'hold_time': 'run on if dog lost, s',
    'pen_side': 'pen: walls both sides within, m',
    'park_distance': 'pen: park before the end, m',
    'park_speed': 'pen: creep speed, m/s',
}
SCENES = {'1': 'one dog herding', '2': 'two dogs', 'person': 'dog + person next to it'}

latest = {'scan': None, 'count': 0, 'status': 'connecting...', 'sheep': None, 'sheep_at': None,
          'fake': None, 'truth': None}
trail = deque(maxlen=300)          # the robot's last positions, for the world view
local_params = Params()            # for the preview and --fake; overridden with name:=value


# ---------- getting scans (and the sheep's decisions) from the robot ----------
def read_robot(host):
    cmd = ['ssh', '-t', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=4',
           f'cas@{host}', REMOTE]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1,
                            encoding='utf-8', errors='replace')
    for line in proc.stdout:
        try:
            if line.startswith('SCAN '):
                scan = json.loads(line[5:])
                latest['scan'] = scan
                latest['count'] += 1
                latest['status'] = host
                if scan.get('pose'):
                    trail.append(tuple(scan['pose'][:2]))
            elif line.startswith('SHEEP '):
                latest['sheep'] = json.loads(line[6:])
                latest['sheep_at'] = time.monotonic()
            elif line.strip():
                print('robot:', line.rstrip())
        except ValueError:          # a garbled line: skip it
            pass
    latest['status'] = 'ssh connection closed'


preview = {'state': new_state(), 'scan': None, 'view': None}


def sheep_view(scan):
    """(what the sheep thinks right now, where that comes from) - for `scan`, the one drawn."""
    if latest['fake']:
        return latest['sheep'], 'FAKE: 2D sim on the laptop, same sheep code'
    if latest['sheep'] is not None and time.monotonic() - latest['sheep_at'] < STALE:
        return latest['sheep'], "ROBOT: the sheep node's own decision"
    if scan is None:
        return None, ''
    if scan is not preview['scan']:                # a new scan: decide once, as the node would
        state = preview['state']
        state['last_cmd'] = None     # the robot is not moving: nothing turns the remembered direction
        ranges = [math.inf if r is None else r for r in scan['r']]
        lin, ang, mode, _ = decide(state, time.monotonic(), scan['a0'], scan['da'], ranges,
                                   0.0, 100.0, local_params)
        preview['view'] = report(state, lin, ang, mode, local_params)
        preview['scan'] = scan
    return preview['view'], 'PREVIEW on the laptop: sheep node not running,\nthe robot does not move'


# ---------- --fake: a 2D world instead of the robot ----------
FOOT_R = 0.05                      # a shoe seen from the lidar: ~10 cm wide
FAKE_STARTS = [((1.0, -1.0, -1.5), (0.2, -1.3)),    # (sheep x, y, heading), (dog x, y)
               ((-0.8, 0.3, 3.0), (-0.5, -0.8)),
               ((0.6, -0.5, 1.0), (0.3, -1.3)),
               ((0.0, -0.3, 0.0), (0.0, -1.3))]


def circle_step(phi, dog, sheep, dt, radius=1.0, speed=0.2):
    """Second dog: walks a circle round the middle of the arena, waits if the sheep is in the way."""
    new = phi + speed / radius * dt
    nx, ny = radius * math.cos(new), radius * math.sin(new)
    if math.hypot(nx - sheep[0], ny - sheep[1]) < 0.6:
        return phi, dog
    return new, (nx, ny, new + math.pi / 2)


def person_feet(dog, side=0.45, apart=0.22):
    """A person walking next to the dog, on its left: two feet side by side."""
    dx, dy, th = dog
    lx, ly = -math.sin(th), math.cos(th)          # the dog's left
    px, py = dx + side * lx, dy + side * ly
    return [(px - apart / 2 * lx, py - apart / 2 * ly), (px + apart / 2 * lx, py + apart / 2 * ly)]


def fake_scan(sheep, walls, circles):
    """The 2D sim's lidar (as test/sim.py), seeing walls and any number of round things."""
    x, y, th = sheep
    out = []
    for i in range(360):
        a = th + math.radians(i)
        dx, dy = math.cos(a), math.sin(a)
        r = min([sim.ray_segment(x, y, dx, dy, *w) for w in walls] +
                [sim.ray_circle(x, y, dx, dy, cx, cy, cr) for cx, cy, cr in circles] + [math.inf])
        out.append(r if 0.12 <= r <= 3.5 else math.inf)
    return out


def fake_world(scene, p):
    """The project's arena (test/sim.py bay_pen): 3 x 3 m, and behind a gate in its top fence
    the pen, a 38 x 60 cm dead-end bay. Dog 1 herds the sheep towards the pen with the
    herding rule and stays outside; scene '2': a second dog walks in circles; 'person': a
    person walks next to dog 1. The sheep runs the real decide(), as the node would."""
    latest['fake'] = scene
    walls, goal = sim.bay_pen()
    dt, inc = 0.1, math.radians(1)
    run = 0
    while True:
        sheep, (gx, gy) = FAKE_STARTS[run % len(FAKE_STARTS)]
        run += 1
        dogs = [(gx, gy, math.pi / 2)] + ([(1.0, 0.0, math.pi)] if scene == '2' else [])
        phi, state = 0.0, new_state()
        trail.clear()
        for k in range(int(90 / dt)):
            dogs[0] = sim.dog_step(dogs[0][0], dogs[0][1], sheep, goal, 0.8, 0.25, dt)
            if scene == '2':
                phi, dogs[1] = circle_step(phi, dogs[1], sheep, dt)
            feet = person_feet(dogs[0]) if scene == 'person' else []
            circles = ([(lx, ly, sim.LEG_R) for d in dogs for lx, ly in sim.legs_world(d)] +
                       [(fx, fy, FOOT_R) for fx, fy in feet])
            ranges = fake_scan(sheep, walls, circles)
            lin, ang, mode, _ = decide(state, k * dt, 0.0, inc, ranges, 0.12, 3.5, p)
            latest['truth'] = {'walls': walls, 'dogs': list(dogs), 'feet': feet}
            latest['scan'] = {'a0': 0.0, 'da': inc, 'pose': list(sheep),
                              'r': [None if math.isinf(r) else round(r, 3) for r in ranges]}
            latest['sheep'] = report(state, lin, ang, mode, p)
            latest['sheep_at'] = time.monotonic()
            latest['count'] += 1
            trail.append(sheep[:2])
            latest['status'] = f'FAKE: 2D sim, {SCENES[scene]}, {k * dt:4.1f} s'
            if mode == 'parked':
                latest['status'] = f'FAKE: parked in the pen after {k * dt:.0f} s - starting again'
                time.sleep(4)
                break
            x, y, th = sheep
            th += ang * dt
            sheep = (x + lin * math.cos(th) * dt, y + lin * math.sin(th) * dt, th)
            time.sleep(dt)
            if min(sim.dist_to_segment(sheep[:2], *w) for w in walls) < sim.SHEEP_R:
                latest['status'] = 'FAKE: sheep touched the fence - starting again'
                time.sleep(2)
                break


# ---------- drawing ----------
fig = plt.figure(figsize=(18, 7.4))
ax_robot = fig.add_axes([0.02, 0.05, 0.33, 0.86])
ax_world = fig.add_axes([0.365, 0.05, 0.33, 0.86])
info = fig.add_axes([0.71, 0.01, 0.28, 0.97])


class View:
    """Turns robot-frame points (x ahead, y left) into points on the screen.

    Robot view: the robot at (0, 0) facing up. World view: the robot at its pose (x, y,
    heading) in the fixed frame - the same formula with another position and turn."""
    def __init__(self, pose=None):
        self.x0, self.y0, self.th = pose if pose is not None else (0.0, 0.0, math.pi / 2)

    def pt(self, x, y):
        c, s = math.cos(self.th), math.sin(self.th)
        return self.x0 + c * x - s * y, self.y0 + s * x + c * y

    def ang(self, a):
        """Screen angle (rad) of the robot-frame direction a."""
        return self.th + a


# a dog seen from above, facing +x, about the size of a Go2 (m); its legs' centre is at (0, 0)
DOG_BODY = [(-0.27, -0.12), (0.21, -0.12), (0.21, 0.12), (-0.27, 0.12)]
DOG_HEAD = [(0.21, -0.08), (0.32, -0.08), (0.37, 0.0), (0.32, 0.08), (0.21, 0.08)]
DOG_LINES = [((0.17, 0.12), (0.17, 0.19)), ((0.17, -0.12), (0.17, -0.19)),      # front legs
             ((-0.19, 0.12), (-0.19, 0.19)), ((-0.19, -0.12), (-0.19, -0.19)),  # back legs
             ((-0.27, 0.0), (-0.39, 0.06))]                                     # tail
BURGER = [(0.07, 0.09), (0.07, -0.09), (-0.07, -0.09), (-0.07, 0.09)]    # TurtleBot3, 14 x 18 cm


def dog_heading(legs):
    """Which way a dog faces (robot frame), guessed from its legs - only for the drawing.

    Its body runs along the legs' long axis: with 4 legs, the main axis of their spread;
    with 3, the middle side of their triangle (the longest is a diagonal, the shortest goes
    side to side); with 2, along them when they are over 35 cm apart (a front and a back
    leg), across them when closer (a left and a right leg - side to side is only ~25 cm).
    The legs cannot tell head from tail, so the head is drawn towards the sheep: a herding
    dog looks at it."""
    cx, cy = centre(legs)
    to_sheep = math.atan2(-cy, -cx)
    if len(legs) >= 4:
        sxx = sum((x - cx) ** 2 for x, _ in legs)
        syy = sum((y - cy) ** 2 for _, y in legs)
        sxy = sum((x - cx) * (y - cy) for x, y in legs)
        axis = 0.5 * math.atan2(2 * sxy, sxx - syy)
    elif len(legs) == 3:
        sides = sorted((math.dist(a, b), a, b) for i, a in enumerate(legs) for b in legs[i + 1:])
        _, (x1, y1), (x2, y2) = sides[1]
        axis = math.atan2(y2 - y1, x2 - x1)
    elif len(legs) == 2:
        (x1, y1), (x2, y2) = legs
        axis = math.atan2(y2 - y1, x2 - x1)
        if math.dist(legs[0], legs[1]) <= 0.35:
            axis += math.pi / 2
    else:
        return to_sheep
    return axis if math.cos(axis - to_sheep) >= 0 else axis + math.pi


def draw_dog(ax, to_screen, x, y, heading, color, possible=False, fill=0.25, lw=2.2, z=4):
    """The dog shape at (x, y), turned to `heading`; returns its outline on the screen."""
    c, s = math.cos(heading), math.sin(heading)

    def tr(px, py):
        return to_screen(x + c * px - s * py, y + s * px + c * py)
    ls = (0, (4, 2)) if possible else '-'
    outline = []
    for shape in (DOG_BODY, DOG_HEAD):
        pts = [tr(*q) for q in shape]
        outline += pts
        ax.add_patch(Polygon(pts, closed=True, fc=to_rgba(color, fill * (0.4 if possible else 1)),
                             ec=color, lw=lw, ls=ls, zorder=z))
    for a, b in DOG_LINES:
        (x1, y1), (x2, y2) = tr(*a), tr(*b)
        ax.plot([x1, x2], [y1, y2], color=color, lw=lw, solid_capstyle='round', zorder=z)
    return outline


def arrow(ax, view, angle, length, color, label, dashed=False):
    a = view.ang(angle)
    x0, y0 = view.pt(0.0, 0.0)
    tip = (x0 + length * math.cos(a), y0 + length * math.sin(a))
    ax.annotate('', xy=tip, xytext=(x0, y0), zorder=6,
                arrowprops=dict(arrowstyle='-|>', color=color, lw=2.5 if dashed else 3.5,
                                ls='--' if dashed else '-', mutation_scale=22,
                                shrinkA=0, shrinkB=0))
    ax.text(x0 + (length + 0.15) * math.cos(a), y0 + (length + 0.15) * math.sin(a), label,
            color=color, fontsize=9, weight='bold', ha='center', va='center', zorder=7, bbox=BACK,
            clip_on=True)


def rings(ax, view, p, world):
    cx, cy = view.pt(0.0, 0.0)
    if not world:
        for rr in (1.0, 2.0, 3.0):
            ax.add_patch(plt.Circle((cx, cy), rr, fill=False, ls=':', color='0.8'))
            ax.text(cx + 0.04, cy - rr + 0.04, f'{rr:.0f} m', fontsize=7, color='0.55')
    ax.add_patch(plt.Circle((cx, cy), p.dog_range, fill=False, ls='-.', lw=0.8, color='0.75'))
    a = math.radians(135)
    for r, name, col in ((p.flee_distance, 'flee', MODE_COLOR['flee']),
                         (p.calm_distance, 'calm', MODE_COLOR['calm'])):
        ax.add_patch(plt.Circle((cx, cy), r, fill=False, ls='--', lw=1.5, color=col))
        ax.text(cx + r * math.cos(a), cy + r * math.sin(a), f'{name} {r:.1f} m ', color=col,
                fontsize=8, ha='right', va='bottom', clip_on=True)
    ax.add_patch(plt.Circle((cx, cy), p.look_ahead, fill=False, ls='-', lw=1.0, color=LOOK))


def draw_pen(ax, view, pen, p, mode):
    """In the pen: the two walls of the narrowing, its end, the way in and the parking spot."""
    axis, front = pen['axis'] or 0.0, pen['front']
    left, right = pen['left'] or 0.3, pen['right'] or 0.3
    c, s = math.cos(axis), math.sin(axis)

    def at(d, lat):           # d metres down the narrowing, lat to its left -> screen
        return view.pt(d * c - lat * s, d * s + lat * c)
    end = front if front is not None else 1.0
    for lat in (left, -right):
        (x1, y1), (x2, y2) = at(-0.05, lat), at(end, lat)
        ax.plot([x1, x2], [y1, y2], color=TEAL, lw=5, alpha=0.45, solid_capstyle='butt', zorder=3)
    if front is not None:
        (x1, y1), (x2, y2) = at(end, left), at(end, -right)
        ax.plot([x1, x2], [y1, y2], color=TEAL, lw=5, alpha=0.45, solid_capstyle='butt', zorder=3)
        spot = max(0.0, end - p.park_distance)     # where the robot's centre will stop
        ax.add_patch(Polygon([at(spot + dx, dy) for dx, dy in BURGER], closed=True, fill=False,
                             ec=TEAL, lw=1.5, ls='--', zorder=4))
        ax.text(*at(spot, 0.0), 'P', color=TEAL, fontsize=9, weight='bold', ha='center',
                va='center', zorder=5)
    if mode == 'pen':
        arrow(ax, view, axis, max(0.2, min(end, 0.8)), TEAL, 'in')


def draw_view(ax, view, scan, sheep, p):
    """One of the two pictures: the scan, and what the sheep made of it. `scan` is passed in,
    not read again: a new one may have arrived meanwhile, with the robot somewhere else."""
    pts = [view.pt(r * math.cos(scan['a0'] + i * scan['da']), r * math.sin(scan['a0'] + i * scan['da']))
           for i, r in enumerate(scan['r']) if r is not None]
    if pts:
        ax.scatter(*zip(*pts), s=5, color='0.6', zorder=2)
    if sheep is not None:
        mode = sheep['mode']
        in_pen = mode in ('pen', 'parked')
        cx, cy = view.pt(0.0, 0.0)
        if not in_pen:
            for a0, a1 in sheep.get('blocked', []):     # directions it cannot drive (red fans)
                ax.add_patch(Wedge((cx, cy), p.look_ahead, math.degrees(view.ang(a0)),
                                   math.degrees(view.ang(a1)), color=RED, alpha=0.3, lw=0, zorder=2))
        if sheep.get('pen') and sheep['pen']['in']:
            draw_pen(ax, view, sheep['pen'], p, mode)
        dogs, others = split_groups(sheep)
        for g in others:                          # legs that are not part of a dog
            ax.scatter(*zip(*[view.pt(*q) for q in g['legs']]), s=28, color=PINK, zorder=3)
            if len(g['legs']) > 1:
                gx, gy = view.pt(*centre(g['legs']))
                ax.text(gx, gy, f"{g['why']}:\nnot a dog", fontsize=8, color='0.3', zorder=7,
                        ha='center', va='center', bbox=BACK, clip_on=True)
        for n, (kind, legs) in enumerate(dogs, 1):    # the dogs, nearest first
            dx, dy = centre(legs)
            d = math.hypot(dx, dy)
            col = GREY if in_pen else RED if d < p.flee_distance else ORANGE if d < p.calm_distance else GREY
            if mode in ('flee', 'boxed in') and d < p.calm_distance:   # pushes the sheep away
                px, py = view.pt(dx, dy)
                ax.plot([cx, px], [cy, py], ls=':', lw=1.8, color=col, zorder=3)
            outline = draw_dog(ax, view.pt, dx, dy, dog_heading(legs), col, possible=(kind != 'dog'))
            ax.scatter(*zip(*[view.pt(*q) for q in legs]), s=36, color=GREY if in_pen else RED, zorder=5)
            # just the number on the dog (? = possible); distance and angle are in the panel
            ax.text(sum(q[0] for q in outline) / len(outline), max(q[1] for q in outline) + 0.04,
                    f'{n}' if kind == 'dog' else f'{n}?', color=col, fontsize=10, weight='bold',
                    ha='center', va='bottom', zorder=7, bbox=BACK, clip_on=True)
        if sheep['wanted'] is not None:
            arrow(ax, view, sheep['wanted'], 1.3, WANTED, 'wanted', dashed=True)
        if sheep['direction'] is not None:
            arrow(ax, view, sheep['direction'], 1.0, CHOSEN, 'chosen')
    robot = Polygon([view.pt(0.15, 0.0), view.pt(-0.08, 0.09), view.pt(-0.08, -0.09)],
                    color=ROBOT, zorder=6)
    ax.add_patch(robot)


def split_groups(sheep):
    """(the dogs as (kind, legs), nearest first; the leg groups that are not dogs)."""
    dogs = sorted(((g['why'], g['legs']) for g in sheep['groups'] if g['why'] in DOG_KINDS),
                  key=lambda kl: math.hypot(*centre(kl[1])))
    return dogs, [g for g in sheep['groups'] if g['why'] not in DOG_KINDS]


def world_extras(ax):
    """World view only: the robot's path, and in --fake the real walls, dogs and feet."""
    if len(trail) > 1:
        ax.plot(*zip(*trail), color=ROBOT, lw=1.3, alpha=0.6, zorder=2)
    truth = latest['truth'] if latest['fake'] else None
    if truth:
        for (x1, y1), (x2, y2) in truth['walls']:
            ax.plot([x1, x2], [y1, y2], color='0.3', lw=2.5, zorder=1)
        for x, y, th in truth['dogs']:
            draw_dog(ax, lambda px, py: (px, py), x, y, th, '0.55', fill=0.08, lw=1.0, z=1)
        for fx, fy in truth['feet']:
            ax.add_patch(plt.Circle((fx, fy), FOOT_R, color='0.55', alpha=0.5, zorder=1))


def setup(ax, box, title):
    ax.clear()
    ax.set_xlim(box[0], box[1])
    ax.set_ylim(box[2], box[3])
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.2)
    ax.set_title(title, fontsize=10)


def draw(_frame):
    info.clear()
    info.axis('off')
    scan = latest['scan']           # read once: the thread may put a newer one there meanwhile
    sheep, source = sheep_view(scan)
    p = local_params
    if sheep and sheep.get('params'):
        p = Params(**{k: v for k, v in sheep['params'].items() if k in NAMES})
    pose = scan.get('pose') if scan else None

    setup(ax_robot, (-VIEW, VIEW, -VIEW, VIEW),
          'ROBOT VIEW - as the sheep sees it: the robot stays in the middle, facing up')
    if pose is not None and latest['fake']:
        box = WORLD_BOX
    elif pose is not None:
        box = (pose[0] - VIEW, pose[0] + VIEW, pose[1] - VIEW, pose[1] + VIEW)
    else:
        box = (-VIEW, VIEW, -VIEW, VIEW)
    setup(ax_world, box, 'WORLD VIEW - ' + ('the 2D sim' if latest['fake'] else 'odometry') +
          ': fixed, the robot moves, the line is its path')
    rings(ax_robot, View(), p, world=False)
    if scan is None:
        ax_robot.text(0, -0.6, 'waiting for scans...\n(type the cas password in the terminal)',
                      ha='center', fontsize=11)
        return
    draw_view(ax_robot, View(), scan, sheep, p)
    if pose is None:
        ax_world.text(0, 0, 'no /odom from the robot:\nno world view', ha='center', va='center',
                      fontsize=11, color='0.4')
    else:
        world_extras(ax_world)
        rings(ax_world, View(pose), p, world=True)
        draw_view(ax_world, View(pose), scan, sheep, p)
    fig.suptitle(f'{latest["status"]}    scans: {latest["count"]}', fontsize=10, x=0.36, y=0.995)
    if sheep is not None:
        panel(sheep, source, p)


def panel(sheep, source, p):
    mode = sheep['mode']
    info.text(0, 1.0, f'SHEEP: {mode.upper()}', color=MODE_COLOR.get(mode, '0.3'), fontsize=22,
              weight='bold', va='top', transform=info.transAxes)
    info.text(0, 0.945, MODE_TEXT.get(mode, ''), color=MODE_COLOR.get(mode, '0.3'), fontsize=10,
              va='top', transform=info.transAxes)
    info.text(0, 0.915, source, fontsize=8.5, style='italic', color='0.3', va='top',
              transform=info.transAxes)
    dogs, others = split_groups(sheep)
    in_pen = mode in ('pen', 'parked')
    sure = sum(1 for kind, _ in dogs if kind == 'dog')
    lines = [f'dogs: {sure} confirmed, {len(dogs) - sure} possible' +
             ('  - ignored, in the pen' if in_pen and dogs else '')]
    for n, (kind, legs) in enumerate(dogs, 1):
        dx, dy = centre(legs)
        d = math.hypot(dx, dy)
        zone = 'in flee' if d < p.flee_distance else 'in calm' if d < p.calm_distance else 'far'
        lines.append(f'  {n} {"confirmed" if kind == "dog" else "possible "} {d:4.2f} m'
                     f' {math.degrees(math.atan2(dy, dx)):+5.0f}°  {len(legs)} legs  {zone}')
    singles = sum(1 for g in others if g['why'] == '1 leg')
    rest = [g['why'] for g in others if g['why'] != '1 leg']
    if singles or rest:
        parts = ([f'{singles} single leg' + ('s' if singles > 1 else '')] if singles else []) + rest
        lines.append('  not dogs: ' + ', '.join(parts))
    lines.append('')
    pen = sheep.get('pen')
    if pen:
        def m(v):
            return 'far' if v is None else f'{v:.2f} m'
        lines.append('pen: ' + ('IN - walls on both sides, the dog stays out' if pen['in'] else
                                'no - needs walls close on both sides'))
        lines.append(f'  walls: left {m(pen["left"])}, right {m(pen["right"])}'
                     f' (in if both <= {p.pen_side:.2f})')
        if pen['in']:
            togo = '' if pen['front'] is None else f', {max(0.0, pen["front"] - p.park_distance):.2f} m to go'
            lines.append(f'  end {m(pen["front"])} ahead, parks at {p.park_distance:.2f} m{togo}')
            lines.append(f'  straight in: {math.degrees(pen["axis"] or 0.0):+.0f}°'
                         '  (parks only when within 8°)')
        lines.append('')
    wanted, chosen = sheep['wanted'], sheep['direction']
    if wanted is not None:
        lines.append(f'wanted {math.degrees(wanted):+5.0f}°  straight away from the dogs')
    if chosen is not None:
        lines.append(f'chosen {math.degrees(chosen):+5.0f}°  the free direction it takes')
        off = abs(math.degrees(wrap(chosen - wanted)))
        if off < 2:
            lines.append(f'  = wanted: nothing closer than {p.look_ahead:.1f} m that way')
        else:
            lines.append(f'  {off:.0f}° off wanted: that way is blocked (red fan)')
    elif mode == 'boxed in':
        lines.append('chosen   none  - no free gap: turns on the spot')
    lin, ang = sheep['linear'] or 0.0, sheep['angular'] or 0.0
    turn = 'left' if ang > 0.01 else 'right' if ang < -0.01 else 'no turn'
    lines += [f'command forward {lin:5.2f} m/s', f'        turn   {ang:+5.2f} rad/s  {turn}', '',
              'parameters ' + ("(the robot's)" if source.startswith('ROBOT') else '(laptop)')]
    for name in NAMES:
        lines.append(f'  {name:<16} {getattr(p, name):5.2f}  {ABOUT.get(name, "")}')
    lines += ['', 'angles: from the robot front, + = left']
    info.text(0, 0.87, '\n'.join(lines), family='monospace', fontsize=8, va='top',
              transform=info.transAxes)


# ---------- main ----------
def parse(argv):
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__)
        sys.exit(0 if argv else 1)
    target, scene, over = argv[0], '1', {}
    for a in argv[1:]:
        if ':=' in a:
            k, val = a.split(':=', 1)
            if k not in NAMES:
                sys.exit(f'unknown parameter "{k}" - known: {", ".join(NAMES)}')
            over[k] = float(val)
        elif target == '--fake' and a in SCENES:
            scene = a
        else:
            sys.exit(f'do not understand "{a}" - see: python scan_viewer.py --help')
    return target, scene, Params(**over)


def main():
    global local_params
    target, scene, local_params = parse(sys.argv[1:])
    if target == '--fake':
        threading.Thread(target=fake_world, args=(scene, local_params), daemon=True).start()
    else:
        threading.Thread(target=read_robot, args=(target,), daemon=True).start()
    fig.animation = FuncAnimation(fig, draw, interval=200, cache_frame_data=False)  # keep it alive
    plt.show()


if __name__ == '__main__':
    main()
