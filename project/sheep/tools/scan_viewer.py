#!/usr/bin/env python3
"""
scan_viewer.py - runs ON YOUR LAPTOP. Live top-down view of the TurtleBot's lidar.

It logs in to the robot over ssh, starts scan_stream.py there, and draws every scan:
  - the robot is the blue triangle in the middle, pointing UP (= robot's front)
  - grey points  = large objects (walls, fence)
  - orange       = medium objects
  - red + label  = small objects (dog legs? hat rods?) with their distance

Usage (PowerShell, laptop on the ZHAW wifi):
    python scan_viewer.py burger1          # real robot (asks for the cas password)
    python scan_viewer.py --fake           # no robot: fake room + walking "dog", to test the viewer

Needs scan_stream.py in the robot's home folder (copy it once with scp).
Close the window to stop.
"""
import json
import math
import subprocess
import sys
import threading
import time

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Polygon

VIEW = 3.0           # metres shown around the robot
GAP = 0.15           # neighbouring points further apart than this = different objects
SMALL = 0.10         # objects narrower than this are "small" (legs, rods)
MEDIUM = 0.40        # narrower than this "medium", otherwise "large"

latest = {'scan': None, 'count': 0, 'status': 'connecting...'}


# ---------- getting scans ----------
def read_robot(host):
    cmd = ['ssh', '-t', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=4', f'cas@{host}',
           "bash -ic 'python3 -u ~/scan_stream.py'"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1)
    for line in proc.stdout:
        if line.startswith('SCAN '):
            latest['scan'] = json.loads(line[5:])
            latest['count'] += 1
            latest['status'] = f'{host}'
    latest['status'] = 'ssh connection closed'


def fake_scans():
    """A 5 x 4 m room, robot near the middle, a 'dog' (4 legs) walking back and forth in front."""
    n, da = 360, 2 * math.pi / 360
    while True:
        t = time.time()
        dog_x, dog_y = 1.2, 0.8 * math.sin(t / 2)                # dog body centre, 1.2 m ahead
        legs = [(dog_x + dx, dog_y + dy) for dx in (-0.2, 0.2) for dy in (-0.15, 0.15)]
        ranges = []
        for i in range(n):
            a = i * da
            c, s = math.cos(a), math.sin(a)
            # walls at x = +2.5 / -2.5, y = +2 / -2
            r = min(d for d in [2.5 / c if c > 1e-6 else 1e9, -2.5 / c if c < -1e-6 else 1e9,
                                2.0 / s if s > 1e-6 else 1e9, -2.0 / s if s < -1e-6 else 1e9])
            for lx, ly in legs:                                  # legs = 3 cm circles
                proj = lx * c + ly * s
                if proj > 0 and (lx * s - ly * c) ** 2 < 0.03 ** 2:
                    r = min(r, proj)
            ranges.append(round(r + 0.01 * math.sin(i * 7.3 + t), 3))
        latest['scan'] = {'a0': 0.0, 'da': da, 'r': ranges}
        latest['count'] += 1
        latest['status'] = 'FAKE data'
        time.sleep(0.2)


# ---------- turning a scan into objects ----------
def clusters_from(scan):
    pts = []
    for i, r in enumerate(scan['r']):
        if r is None:
            continue
        a = scan['a0'] + i * scan['da']
        pts.append((r * math.cos(a), r * math.sin(a)))      # x forward, y left
    groups, cur = [], []
    for p in pts:
        if cur and math.dist(p, cur[-1]) > GAP:
            groups.append(cur)
            cur = []
        cur.append(p)
    if cur:
        groups.append(cur)
    if len(groups) > 1 and math.dist(groups[0][0], groups[-1][-1]) <= GAP:
        groups[0] = groups.pop() + groups[0]
    return groups


# ---------- drawing ----------
fig, ax = plt.subplots(figsize=(7, 7))


def to_screen(x, y):
    return -y, x          # robot front = up, robot left = left


def draw(_frame):
    ax.clear()
    ax.set_xlim(-VIEW, VIEW)
    ax.set_ylim(-VIEW, VIEW)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    for rr in (0.5, 1.0, 2.0, 3.0):
        ax.add_patch(plt.Circle((0, 0), rr, fill=False, ls=':', color='0.6'))
        ax.text(0.03, rr + 0.03, f'{rr} m', fontsize=8, color='0.4')
    ax.add_patch(Polygon([(0, 0.15), (-0.09, -0.08), (0.09, -0.08)], color='#4a7cff'))
    ax.set_title(f'{latest["status"]}   scans received: {latest["count"]}\n'
                 'up = robot front   red = small objects (legs?)', fontsize=10)

    scan = latest['scan']
    if scan is None:
        ax.text(0, -0.5, 'waiting for scans...\n(type the cas password in the terminal)',
                ha='center', fontsize=11)
        return
    for g in clusters_from(scan):
        xs, ys = zip(*[to_screen(x, y) for x, y in g])
        width = math.dist(g[0], g[-1])
        if width < SMALL:
            color, size = 'red', 30
        elif width < MEDIUM:
            color, size = 'orange', 15
        else:
            color, size = '0.5', 6
        ax.scatter(xs, ys, s=size, color=color)
        if width < MEDIUM:
            cx = sum(p[0] for p in g) / len(g)
            cy = sum(p[1] for p in g) / len(g)
            dist = math.hypot(cx, cy)
            ang = math.degrees(math.atan2(cy, cx))
            if dist <= VIEW:
                sx, sy = to_screen(cx, cy)
                ax.annotate(f'{dist:.2f} m\n{ang:+.0f}°', (sx, sy), xytext=(6, 6),
                            textcoords='offset points', fontsize=8, color=color)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    if sys.argv[1] == '--fake':
        target = fake_scans
        args = ()
    else:
        target = read_robot
        args = (sys.argv[1],)
    threading.Thread(target=target, args=args, daemon=True).start()
    _anim = FuncAnimation(fig, draw, interval=200, cache_frame_data=False)
    plt.show()


if __name__ == '__main__':
    main()
