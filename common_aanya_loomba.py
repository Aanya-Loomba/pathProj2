from __future__ import annotations

import argparse
import heapq
import math
import os
import time
from collections import deque
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import imageio.v2 as imageio
import numpy as np
import pygame


# ---------------------------
# Problem constants
# ---------------------------
WIDTH = 180
HEIGHT = 50
CLEARANCE = 2
SCALE = 8  # display scale for pygame

FREE_COLOR = (245, 245, 245)
OBSTACLE_COLOR = (0, 0, 0)
EXPLORED_COLOR = (184, 239, 255)
PATH_COLOR = (0, 35, 197)
START_COLOR = (255, 143, 219)
GOAL_COLOR = (255, 215, 40)
TEXT_COLOR = (230, 167, 96)
BACKGROUND_COLOR = (255, 255, 255)

Node = Tuple[int, int]


# ---------------------------
# 8 actions
# Coordinates are in the map frame:
# origin at bottom-left, +x right, +y up.
# ---------------------------
def move_right(node: Node) -> Node:
    x, y = node
    return x + 1, y



def move_left(node: Node) -> Node:
    x, y = node
    return x - 1, y



def move_up(node: Node) -> Node:
    x, y = node
    return x, y + 1



def move_down(node: Node) -> Node:
    x, y = node
    return x, y - 1



def move_up_right(node: Node) -> Node:
    x, y = node
    return x + 1, y + 1



def move_up_left(node: Node) -> Node:
    x, y = node
    return x - 1, y + 1



def move_down_right(node: Node) -> Node:
    x, y = node
    return x + 1, y - 1



def move_down_left(node: Node) -> Node:
    x, y = node
    return x - 1, y - 1


BFS_ACTIONS = [
    (move_right, 1.0),
    (move_left, 1.0),
    (move_up, 1.0),
    (move_down, 1.0),
    (move_up_right, 1.0),
    (move_up_left, 1.0),
    (move_down_right, 1.0),
    (move_down_left, 1.0),
]

DIJKSTRA_ACTIONS = [
    (move_right, 1.0),
    (move_left, 1.0),
    (move_up, 1.0),
    (move_down, 1.0),
    (move_up_right, 1.4),
    (move_up_left, 1.4),
    (move_down_right, 1.4),
    (move_down_left, 1.4),
]


# ---------------------------
# Utility helpers
# ---------------------------
def ensure_pygame_ready() -> None:
    """Initialize pygame safely, including in headless environments."""
    if "DISPLAY" not in os.environ and "SDL_VIDEODRIVER" not in os.environ:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    if not pygame.get_init():
        pygame.init()
    if not pygame.font.get_init():
        pygame.font.init()



def to_row_col(node: Node) -> Tuple[int, int]:
    """Convert map-frame (x, y) to numpy image indices (row, col)."""
    x, y = node
    row = HEIGHT - 1 - y
    col = x
    return row, col



def to_screen_rect(node: Node) -> pygame.Rect:
    """Convert a node to a rectangle on the pygame canvas."""
    x, y = node
    px = x * SCALE
    py = (HEIGHT - 1 - y) * SCALE
    return pygame.Rect(px, py, SCALE, SCALE)



def in_bounds(node: Node) -> bool:
    x, y = node
    return 0 <= x < WIDTH and 0 <= y < HEIGHT



def fill_holes(binary_mask: np.ndarray) -> np.ndarray:
    """
    Fill holes in a binary mask.
    This makes inner voids of letters/digits (like A, 8, 0)
    count as obstacle too.
    """
    h, w = binary_mask.shape
    background = ~binary_mask
    visited = np.zeros_like(binary_mask, dtype=bool)
    queue = deque()

    # Start flood fill from the border background pixels.
    for r in range(h):
        for c in (0, w - 1):
            if background[r, c] and not visited[r, c]:
                visited[r, c] = True
                queue.append((r, c))
    for c in range(w):
        for r in (0, h - 1):
            if background[r, c] and not visited[r, c]:
                visited[r, c] = True
                queue.append((r, c))

    while queue:
        r, c = queue.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and background[nr, nc] and not visited[nr, nc]:
                visited[nr, nc] = True
                queue.append((nr, nc))

    holes = background & ~visited
    return binary_mask | holes



def dilate_mask(binary_mask: np.ndarray, radius: int) -> np.ndarray:
    """Simple binary dilation with a circular structuring element."""
    if radius <= 0:
        return binary_mask.copy()

    h, w = binary_mask.shape
    dilated = np.zeros_like(binary_mask, dtype=bool)
    offsets = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy <= radius * radius:
                offsets.append((dy, dx))

    points = np.argwhere(binary_mask)
    for r, c in points:
        for dy, dx in offsets:
            nr, nc = r + dy, c + dx
            if 0 <= nr < h and 0 <= nc < w:
                dilated[nr, nc] = True
    return dilated



def choose_font(obstacle_text: str, max_width: int, max_height: int) -> pygame.font.Font:
    """Pick a big built-in pygame font that fits inside the map."""
    for size in range(64, 6, -1):
        font = pygame.font.SysFont("arial", size)
        text_surface = font.render(obstacle_text, True, TEXT_COLOR)
        if text_surface.get_width() <= max_width and text_surface.get_height() <= max_height:
            return font
    return pygame.font.Font(None, 18)



def build_obstacle_map(obstacle_text: str = "AL8880", clearance: int = CLEARANCE) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create the blocked-space map.

    Returns
    -------
    blocked : bool array of shape (HEIGHT, WIDTH)
        True where the robot cannot go.
    hard_obstacle : bool array of shape (HEIGHT, WIDTH)
        Text obstacle before clearance inflation. Useful for visualization.

    Notes
    -----
    - Walls are modeled analytically using half-plane style inequalities.
    - The user-specific text obstacle is rasterized with pygame, hole-filled,
      and then inflated by the clearance value.
    """
    ensure_pygame_ready()

    blocked = np.zeros((HEIGHT, WIDTH), dtype=bool)

    # Walls with clearance. This is equivalent to bloating the walls by 2 mm.
    # x < clearance, x > WIDTH-1-clearance, y < clearance, y > HEIGHT-1-clearance
    for y in range(HEIGHT):
        for x in range(WIDTH):
            if x < clearance or x >= WIDTH - clearance or y < clearance or y >= HEIGHT - clearance:
                row, col = to_row_col((x, y))
                blocked[row, col] = True

    # Render text in the free-space window.
    text_surface = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    max_width = WIDTH - 12
    max_height = HEIGHT - 10
    char_gap = 6  # change this value to increase/decrease spacing

    font = choose_font(obstacle_text, max_width=max_width, max_height=max_height)

    char_surfaces = [font.render(ch, True, TEXT_COLOR) for ch in obstacle_text]

    total_width = sum(s.get_width() for s in char_surfaces) + char_gap * (len(char_surfaces) - 1)
    max_char_height = max(s.get_height() for s in char_surfaces)

    x = (WIDTH - total_width) // 2
    y = (HEIGHT - max_char_height) // 2

    for s in char_surfaces:
        text_surface.blit(s, (x, y))
        x += s.get_width() + char_gap

    alpha = pygame.surfarray.array_alpha(text_surface).T  # shape -> (HEIGHT, WIDTH)
    text_mask = alpha > 0

    # Fill inner holes so counters of letters/digits are also obstacles.
    text_mask = fill_holes(text_mask)
    inflated_text_mask = dilate_mask(text_mask, clearance)

    blocked |= inflated_text_mask
    hard_obstacle = text_mask.copy()
    return blocked, hard_obstacle



def is_obstacle(node: Node, blocked: np.ndarray) -> bool:
    if not in_bounds(node):
        return True
    row, col = to_row_col(node)
    return bool(blocked[row, col])



def get_neighbors(node: Node, blocked: np.ndarray, algorithm: str) -> Iterable[Tuple[Node, float]]:
    actions = BFS_ACTIONS if algorithm == "bfs" else DIJKSTRA_ACTIONS
    for action_fn, cost in actions:
        nxt = action_fn(node)
        if in_bounds(nxt) and not is_obstacle(nxt, blocked):
            yield nxt, cost



def reconstruct_path(parent: Dict[Node, Optional[Node]], start: Node, goal: Node) -> List[Node]:
    """
    Since the search starts from the goal and expands backward,
    parent[start] points toward the goal.
    So following parent from start naturally gives start -> goal.
    """
    path = []
    current = start
    while current is not None:
        path.append(current)
        current = parent[current]
    if not path or path[-1] != goal:
        return []
    return path



def backward_bfs(start: Node, goal: Node, blocked: np.ndarray) -> Tuple[List[Node], List[Node]]:
    queue = deque([goal])
    visited = {goal}
    parent: Dict[Node, Optional[Node]] = {goal: None}
    explored_order: List[Node] = []

    while queue:
        current = queue.popleft()
        explored_order.append(current)

        if current == start:
            return reconstruct_path(parent, start, goal), explored_order

        for neighbor, _ in get_neighbors(current, blocked, algorithm="bfs"):
            if neighbor in visited:
                continue
            visited.add(neighbor)
            parent[neighbor] = current
            queue.append(neighbor)

    return [], explored_order



def backward_dijkstra(start: Node, goal: Node, blocked: np.ndarray) -> Tuple[List[Node], List[Node], float]:
    pq: List[Tuple[float, Node]] = [(0.0, goal)]
    parent: Dict[Node, Optional[Node]] = {goal: None}
    cost_to_come: Dict[Node, float] = {goal: 0.0}
    closed = set()
    explored_order: List[Node] = []

    while pq:
        current_cost, current = heapq.heappop(pq)
        if current in closed:
            continue

        closed.add(current)
        explored_order.append(current)

        if current == start:
            return reconstruct_path(parent, start, goal), explored_order, current_cost

        for neighbor, step_cost in get_neighbors(current, blocked, algorithm="dijkstra"):
            if neighbor in closed:
                continue
            new_cost = current_cost + step_cost
            if new_cost < cost_to_come.get(neighbor, math.inf):
                cost_to_come[neighbor] = new_cost
                parent[neighbor] = current
                heapq.heappush(pq, (new_cost, neighbor))

    return [], explored_order, math.inf



def make_base_surface(blocked: np.ndarray, hard_obstacle: np.ndarray, start: Node, goal: Node) -> pygame.Surface:
    surface = pygame.Surface((WIDTH * SCALE, HEIGHT * SCALE))
    surface.fill(BACKGROUND_COLOR)

    # Draw free/blocked space.
    for y in range(HEIGHT):
        for x in range(WIDTH):
            node = (x, y)
            rect = to_screen_rect(node)
            row, col = to_row_col(node)
            if blocked[row, col]:
                color = (100, 100, 100) if not hard_obstacle[row, col] else OBSTACLE_COLOR
                pygame.draw.rect(surface, color, rect)
            else:
                pygame.draw.rect(surface, FREE_COLOR, rect)

    pygame.draw.circle(surface, START_COLOR, rect_center(start), max(2, SCALE // 2))
    pygame.draw.circle(surface, GOAL_COLOR, rect_center(goal), max(2, SCALE // 2))
    return surface



def rect_center(node: Node) -> Tuple[int, int]:
    rect = to_screen_rect(node)
    return rect.x + SCALE // 2, rect.y + SCALE // 2



def surface_to_frame(surface: pygame.Surface) -> np.ndarray:
    frame = pygame.surfarray.array3d(surface)
    return np.transpose(frame, (1, 0, 2))



def handle_pygame_events() -> None:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            raise SystemExit



def animate_result(
    blocked: np.ndarray,
    hard_obstacle: np.ndarray,
    explored_order: Sequence[Node],
    path: Sequence[Node],
    start: Node,
    goal: Node,
    output_path: Optional[Path],
    fps: int = 30,
    show_window: bool = True,
) -> None:
    """Animate exploration first, then the final path, and optionally save a video."""
    ensure_pygame_ready()

    window_size = (WIDTH * SCALE, HEIGHT * SCALE)
    use_display = show_window and os.environ.get("SDL_VIDEODRIVER", "") != "dummy"
    screen = pygame.display.set_mode(window_size) if use_display else pygame.Surface(window_size)
    if use_display:
        pygame.display.set_caption("Backward BFS / Dijkstra")

    canvas = make_base_surface(blocked, hard_obstacle, start, goal)
    frames: List[np.ndarray] = []

    def refresh_and_capture() -> None:
        pygame.draw.circle(canvas, START_COLOR, rect_center(start), max(2, SCALE // 2))
        pygame.draw.circle(canvas, GOAL_COLOR, rect_center(goal), max(2, SCALE // 2))
        screen.blit(canvas, (0, 0))
        if use_display:
            pygame.display.flip()
            handle_pygame_events()
        if output_path is not None:
            frames.append(surface_to_frame(screen.copy()))

    # Initial frame.
    refresh_and_capture()

    # Exploration animation.
    explore_batch = 40
    for i, node in enumerate(explored_order, start=1):
        pygame.draw.rect(canvas, EXPLORED_COLOR, to_screen_rect(node))
        if i % explore_batch == 0 or i == len(explored_order):
            refresh_and_capture()

    # Path animation (slower so that it is clearly visible).
    for node in path:
        pygame.draw.rect(canvas, PATH_COLOR, to_screen_rect(node))
        refresh_and_capture()

    # Hold last frame a bit longer.
    for _ in range(12):
        refresh_and_capture()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with imageio.get_writer(output_path, fps=fps, codec="libx264") as writer:
            for frame in frames:
                writer.append_data(frame)

        print(f"Saved animation to: {output_path}")

    if use_display:
        wait_until = time.time() + 1.5
        while time.time() < wait_until:
            handle_pygame_events()
            pygame.time.delay(20)



def parse_two_ints(text: str) -> Node:
    clean = text.replace(",", " ").split()
    if len(clean) != 2:
        raise ValueError("Enter exactly two integers: x y")
    return int(clean[0]), int(clean[1])



def prompt_for_node(name: str, blocked: np.ndarray) -> Node:
    while True:
        raw = input(f"Enter {name} node as x y (origin at bottom-left): ").strip()
        try:
            node = parse_two_ints(raw)
        except ValueError as exc:
            print(exc)
            continue

        if not in_bounds(node):
            print(f"{name.title()} node {node} is outside the map. Valid range: x in [0, {WIDTH - 1}], y in [0, {HEIGHT - 1}].")
            continue
        if is_obstacle(node, blocked):
            print(f"{name.title()} node {node} lies in obstacle/clearance space. Enter a new node.")
            continue
        return node



def run_planner(
    algorithm: str,
    start: Node,
    goal: Node,
    obstacle_text: str,
    output_video: Optional[str],
    show_window: bool,
) -> None:
    blocked, hard_obstacle = build_obstacle_map(obstacle_text)

    if is_obstacle(start, blocked):
        raise ValueError(f"Start node {start} lies in obstacle/clearance space.")
    if is_obstacle(goal, blocked):
        raise ValueError(f"Goal node {goal} lies in obstacle/clearance space.")

    print(f"Running backward {algorithm.upper()} from goal {goal} to start {start}...")
    tic = time.time()

    if algorithm == "bfs":
        path, explored_order = backward_bfs(start, goal, blocked)
        path_cost = float(len(path) - 1) if path else math.inf
    else:
        path, explored_order, path_cost = backward_dijkstra(start, goal, blocked)

    runtime = time.time() - tic

    print(f"Explored nodes: {len(explored_order)}")
    print(f"Runtime: {runtime:.4f} s")
    if not path:
        print("No path found.")
        return

    print(f"Path length (nodes): {len(path)}")
    print(f"Path cost: {path_cost:.3f}")

    animate_result(
        blocked=blocked,
        hard_obstacle=hard_obstacle,
        explored_order=explored_order,
        path=path,
        start=start,
        goal=goal,
        output_path=Path(output_video) if output_video else None,
        show_window=show_window,
    )



def build_argument_parser(algorithm: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"Backward {algorithm.upper()} for a point robot on a 180x50 grid using pygame visualization."
    )
    parser.add_argument("--start", nargs=2, type=int, metavar=("X", "Y"), help="Start node in map frame")
    parser.add_argument("--goal", nargs=2, type=int, metavar=("X", "Y"), help="Goal node in map frame")
    parser.add_argument(
        "--text",
        type=str,
        default="AL8880",
        help="Text obstacle to place in the map. Replace with my initials(AL) + last 4 UID digits(8880).",
    )
    parser.add_argument(
        "--video",
        type=str,
        default=f"outputs/backward_{algorithm}.mp4",
        help="Path of the video file to save.",
    )
    parser.add_argument(
        "--no-window",
        action="store_true",
        help=".",
    )
    return parser



def main(algorithm: str) -> None:
    ensure_pygame_ready()
    parser = build_argument_parser(algorithm)
    args = parser.parse_args()

    blocked, _ = build_obstacle_map(args.text)

    if args.start is None:
        start = prompt_for_node("start", blocked)
    else:
        start = tuple(args.start)
        if not in_bounds(start) or is_obstacle(start, blocked):
            raise ValueError(f"Invalid start node: {start}")

    if args.goal is None:
        goal = prompt_for_node("goal", blocked)
    else:
        goal = tuple(args.goal)
        if not in_bounds(goal) or is_obstacle(goal, blocked):
            raise ValueError(f"Invalid goal node: {goal}")

    run_planner(
        algorithm=algorithm,
        start=start,
        goal=goal,
        obstacle_text=args.text,
        output_video=args.video,
        show_window=not args.no_window,
    )


if __name__ == "__main__":
    main("dijkstra")