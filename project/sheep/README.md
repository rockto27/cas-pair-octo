# sheep - a TurtleBot3 that flees from the Go2

Stands still. When the dog comes closer than 1.2 m it runs away from it - around fences and
through openings it fits through - and calms down again when the dog is more than 1.6 m away.
Lidar only; it never talks to the dog.

## How it decides (every 0.1 s) - `sheep/decide.py`

1. **Find the dog.** Split the scan into objects. A *leg* is a small object (< 12 cm) with
   empty space behind it on both sides. A *dog* is 2-4 legs within 60 cm of each other.
   Single legs (chair, foot) and fence points seen at a flat angle do not count.
2. **Flee or calm**, with hysteresis: start fleeing below `flee_distance` (1.2 m), stop above
   `calm_distance` (1.6 m). Dog lost for a moment while fleeing: keep running for 1 s.
3. **Pick a direction - "follow the gap".** Wanted: straight away from the dog. Every point
   closer than `look_ahead` (0.6 m) blocks the directions in which the robot body would hit
   it. Of the directions left free, take the one closest to the wanted one. So the sheep goes
   straight away when it can, slides along a fence when it can't, and goes through an
   opening when the opening is roughly away from the dog - but never through one it does
   not fit (robot 18 cm + 3 cm each side).
4. **Drive.** Turn towards that direction; drive forward only when roughly facing it.

Safety as in random_walk: no scan for 0.5 s -> stop; Ctrl+C -> stop.

## Test on the laptop (no robot, no ROS)

```
python -m pytest test/          # 20 tests: dog detection, gaps, and whole herding runs in a 2D sim
python test/plot_sim.py         # draws three herding runs to sheep_run.png
```

## Run on the TurtleBot

```
cd ~/octo/src/cas-pair-octo && git pull && git sparse-checkout add project/sheep
cd ~/octo && colcon build --symlink-install --packages-select sheep && source install/setup.bash
ros2 launch sheep sheep.launch.py flee_speed:=0.08      # slow first
```

Arena: solid fence panels (posts or mesh look like legs), opening >= 40 cm.
