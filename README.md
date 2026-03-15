# Backward BFS and Backward Dijkstra for a Point Robot

This package contains a simple Python 3 implementation of:
- **Backward BFS**
- **Backward Dijkstra**

The search starts from the **goal node** and expands toward the **start node**.
Once the start node is popped, the code backtracks using the stored parent relation to produce the final path from **start -> goal**.

## Files

- `BW-BFS_aanya_loomba.py` - runs backward BFS
- `BW-dijkstra_aanya_loomba.py` - runs backward Dijkstra
- `planner_common.py` - shared map, search, backtracking, and pygame visualization code
- `demo_bfs.mp4` - sample BFS animation
- `demo_dijkstra.mp4` - sample Dijkstra animation

## Map assumptions

- Workspace size: **180 x 50 mm**
- Point robot radius: **0**
- Clearance: **2 mm**
- 8-connected action set
- Border walls are treated as obstacles with clearance inflation
- A text obstacle is placed in the middle of the map

The code uses a text obstacle string that you can set with `--text`.

Example:
```bash
--text AL8880
```

## Dependencies

Install these first:

```bash
pip3 install pygame numpy imageio
```

## How to run

### Backward BFS

```bash
python BW-BFS_aanya_loomba.py
```

### Backward Dijkstra

```bash
python BW-dijkstra_aanya_loomba.py
```

The scripts will ask for:
- start node as `x y`
- goal node as `x y`

Coordinates must be given in the **map frame** with origin at the **bottom-left**.

## Example commands

### Headless run + save video

```bash
python BW-BFS_aanya_loomba.py --start 10 10 --goal 170 40 --text AL8880 --video demo_bfs.mp4 --no-window

python BW-dijkstra_aanya_loomba.py --start 10 10 --goal 170 40 --text AL8880 --video demo_dijkstra.mp4 --no-window
```

### Interactive run with pygame window

```bash
python BW-BFS_aanya_loomba.py --start 10 10 --goal 170 40 --text AL8880
python BW-dijkstra_aanya_loomba.py --start 10 10 --goal 170 40 --text AL8880
```

## What the code does

1. Creates the obstacle map.
2. Validates start and goal nodes.
3. Runs backward search from `goal -> start`.
4. Stores parent links for backtracking.
5. Animates explored nodes first.
6. Animates the final path after exploration is complete.
7. Saves the animation as a video.

## Notes

- BFS uses cost `1.0` for all 8 moves.
- Dijkstra uses cost `1.0` for axial moves and `1.4` for diagonal moves.
- The text obstacle is rasterized using pygame, hole-filled, and inflated by the clearance value.
- The wall obstacles are modeled directly using coordinate inequalities.
- Runtime is printed in the terminal.