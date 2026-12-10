"""Draw one herding run (laptop, needs matplotlib):  python test/plot_sim.py  [out.png]"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import sim   # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else 'sheep_run.png'
runs = [((0.6, -0.5, 1.0), (0.3, -1.3)), ((-0.8, 0.3, 3.0), (-0.5, -0.8)),
        ((1.0, -1.0, -1.5), (0.2, -1.3))]
fig, axes = plt.subplots(1, len(runs), figsize=(5 * len(runs), 5.5))
walls, goal = sim.pen()
for ax, (sheep, dog) in zip(axes, runs):
    r = sim.run(sheep, dog)
    for (x1, y1), (x2, y2) in walls:
        ax.plot([x1, x2], [y1, y2], color='0.3', lw=3)
    ax.plot(*zip(*r['dog_path']), color='#e67e22', lw=1.5, label='dog')
    ax.plot(*zip(*r['path']), color='#4a7cff', lw=2, label='sheep')
    ax.plot(*sheep[:2], 'o', color='#4a7cff')
    ax.plot(*dog, 'o', color='#e67e22')
    ax.set_title(f"{r['result']} after {r['time']:.0f} s")
    ax.set_aspect('equal')
    ax.set_xlim(-1.7, 1.7)
    ax.set_ylim(-1.7, 2.7)
    ax.legend(loc='lower right', fontsize=8)
fig.suptitle('Sheep herded through a 40 cm opening (2D sim; dot = start)')
fig.tight_layout()
fig.savefig(out, dpi=90)
print('saved', out)
