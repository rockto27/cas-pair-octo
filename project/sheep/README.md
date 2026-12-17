# sheep - a TurtleBot3 that flees from the Go2, into the pen

Stands still. When the dog comes closer than 1.2 m it runs away from it - around fences and
through openings it fits through - and calms down again when the dog is more than 1.6 m away.
Once the dog has driven it into the **pen** - a narrowing, walls close on both sides - it is
calm whatever the dog does (the dog does not come in), creeps to the end and parks there,
straight, for the arm. Lidar only; it never talks to the dog.

## The pen: build it like this

```
            ┌────────┐
            │  bay   │  the pen: a dead-end bay, 35-40 cm wide, 60-80 cm deep.
            │        │  The sheep parks 20 cm before its end, in the middle, straight.
            │  [P]   │  The arm stands next to the end.
            │        │
  ──────────┘        └──────────   arena fence; the bay's mouth is the gate
       arena (the dog stays here)
```

- **Width 35-40 cm**: the Burger is 18 cm wide. It has to fit in while fleeing (18 cm + 6 cm
  `clearance` each side = 30 cm), and the sides must be within 25 cm (`pen_side`) to count
  as the pen. Narrower = it parks more precisely; wider = more spread
- **Depth 60-80 cm**: the robot parks with its centre `park_distance` (20 cm) before the end
- **Solid, light-coloured walls at lidar height** (~17 cm): the lidar must see them. A black or
  shiny end wall the lidar misses would not stop it - it only parks at a wall it sees
- **The Go2 stays outside** (e.g. a keep-out zone in its Nav2 map). The sheep ignores dogs
  in the pen, so a dog walking in would not be noticed

In the 2D sim the dog herded it in every time - the 4 starts in `test/test_sim.py`, and 20
random ones for bays 34-45 cm wide and 60-80 cm deep - and it parked within ±2 cm of the
middle, at the same depth, straight. The real robot will
be less exact - wheel slip, lidar noise. Measure it: for the arm's scripted-vs-ACT comparison
the turtle should park *slightly differently* each time, and the sim says that may not happen
by itself. If it parks too exactly, make the variation on purpose (another bay width, or
another `park_distance` per trial) and write down how.

**On top of the turtle** (the arm's cup, the AprilTag for the Go2's camera): mount it above the
lidar on posts **within 12 cm of the lidar's centre** - the lidar sees nothing closer than
12 cm. Posts further out show up as thin objects right next to the sheep: legs, so dogs.

## How it decides (every 0.1 s) - `sheep/decide.py`

0. **In the pen?** Walls within `pen_side` (25 cm) on both sides - measured where a quarter of
   the rays to each side (45-135 deg) see a wall - is the narrowing. To leave it, 10 cm more.
   In the pen: calm, no fleeing. Creep at `park_speed` (5 cm/s) straight down the narrowing:
   of the directions up to 45 deg left and right, those the robot could drive (nearly) the
   farthest - the middle one is the narrowing's axis. Close to the end, square to the end
   wall instead (a straight line fitted through it). Park `park_distance` before the end;
   standing crooked there (> 8 deg), turn straight on the spot first. Steps 1-4 only happen
   outside the pen.
1. **Find the dogs.** Split the scan into objects. A *leg* is a small object (< 12 cm) with
   empty space behind it on both sides; fence points seen at a flat angle do not count.
   Legs within 60 cm of each other form a group, cut into dog-sized parts (all legs within
   `dog_size`, 60 cm):
   - **4 legs = a confirmed dog.** In a bigger group, 4 legs count only if they stand like the
     Go2's (corners of a `dog_length` x `dog_width` = 45 x 25 cm rectangle, within `dog_fit`)
   - **2-3 legs = a possible dog.** The Go2 coming straight at the sheep shows only its 2
     front legs, so a possible dog is often the real one: the sheep flees from both kinds
   - **more than 4 legs** are split: the Go2 with a person's feet next to it = a dog and a
     possible dog; two dogs side by side = two dogs
   - 1 leg (a chair leg, a foot) is not a dog, nor are legs on both sides of the sheep
   With a person standing right next to the dog, one 2D scan cannot always tell feet from
   legs: the viewer's labels may mix them, the sheep flees either way.
2. **Flee or calm**, with hysteresis: start fleeing below `flee_distance` (1.2 m), stop above
   `calm_distance` (1.6 m). Dog lost for a moment while fleeing: keep running for 1 s.
3. **Pick a direction - "follow the gap".** Wanted: straight away from the dogs, nearer
   ones pushing harder. Every point closer than `look_ahead` (0.6 m) blocks the directions in
   which the robot body would hit it. Of the directions left free, take the one closest to
   the wanted one. So the sheep goes straight away when it can, slides along a fence when it
   can't, and goes through an opening when the opening is roughly away from the dog - but
   never through one it does not fit (robot 18 cm + 6 cm each side). Anything further than
   `look_ahead` blocks nothing yet: CHOSEN equals WANTED until a fence is within 0.6 m.
4. **Drive.** Turn towards that direction; drive forward only when roughly facing it.

Safety as in random_walk: no scan for 0.5 s -> stop; Ctrl+C -> stop.

## Test on the laptop (no robot, no ROS)

```
python -m pytest test/          # 52 tests: dogs, gaps, the pen, and whole herding runs in a 2D sim
python test/plot_sim.py         # draws three herding runs to sheep_run.png
```

## Watch what it thinks - `tools/scan_viewer.py` (laptop)

Two views side by side, and a panel:

- **robot view**: the robot stays in the middle facing up, the world turns around it. This is
  how the sheep sees it: all angles are from its front. Once it has turned to flee, WANTED
  and CHOSEN both point straight up - that is the robot frame, not a bug
- **world view**: a fixed frame (the robot's `/odom`, or the sim), fences stay put, the robot
  moves, with its path behind it. In `--fake` also the real walls, dogs and feet (grey).
  Without `/odom` from the robot it says so
- **dog shapes**, numbered from the nearest. Solid: confirmed, dashed: possible. Red: inside
  `flee_distance`, orange: inside `calm_distance`, grey: too far - or ignored, in the pen
- **WANTED** (blue dashed): straight away from the dogs. **CHOSEN** (green): the free direction
  it turns to. **Red fans**: blocked directions (something within `look_ahead`) - only when
  WANTED falls in a red fan does CHOSEN differ from it; the panel says by how much and why
- **teal walls**: in the pen - the narrowing's walls, the way in, and the dashed outline "P"
  where it will park
- the panel: the mode (CALM / FLEE / BOXED IN / PEN / PARKED / NO SCAN), the dogs, the pen
  (wall distances, end, way in), the speed command and all parameters

Where the sheep's view comes from:

- sheep node running: the robot's own decision, sent by the node on `/sheep/debug`, with
  the parameters it really runs with
- sheep node not running: a PREVIEW worked out on the laptop with the same `decide.py` -
  the robot does not move, a safe way to check dog and pen detection

```
cd project/sheep/tools
python scan_viewer.py burger1                     # real robot (cas password)
python scan_viewer.py burger1 flee_distance:=1.0  # preview with other parameters
python scan_viewer.py --fake                      # no robot: 2D sim, the dog herds the sheep
                                                  # into the pen, where it parks
python scan_viewer.py --fake 2                    # ... with a second dog
python scan_viewer.py --fake person               # ... with a person walking next to the dog
```

## Run on the TurtleBot

```
cd ~/octo/src/cas-pair-octo && git pull && git sparse-checkout add project/sheep
cd ~/octo && colcon build --symlink-install --packages-select sheep && source install/setup.bash
ros2 launch sheep sheep.launch.py flee_speed:=0.08      # slow first
```

Arena: solid fence panels (posts or mesh look like legs), the pen as above.
