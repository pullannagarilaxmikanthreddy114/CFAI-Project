import heapq
from collections import deque

# ─────────────────────────────────────────────────────────────────────────────
#  CAMPUS GRAPH DATA
# ─────────────────────────────────────────────────────────────────────────────

EDGES = [
    ("Main Gate",    "Admin Block",   3, 4,  True),
    ("Main Gate",    "Hostel A",      5, 7,  True),
    ("Admin Block",  "Library",       4, 5,  False),
    ("Admin Block",  "Canteen",       6, 8,  True),
    ("Library",      "Lab Block",     3, 4,  False),
    ("Library",      "Canteen",       4, 5,  True),
    ("Lab Block",    "Auditorium",    3, 4,  False),
    ("Lab Block",    "Canteen",       5, 6,  True),
    ("Auditorium",   "Sports Ground", 4, 5,  True),
    ("Canteen",      "Sports Ground", 5, 7,  True),
    ("Canteen",      "Hostel A",      4, 5,  True),
    ("Sports Ground","Hostel A",      6, 8,  True),
]

LOCATIONS = [
    "Main Gate", "Admin Block", "Library", "Lab Block",
    "Auditorium", "Canteen", "Sports Ground", "Hostel A"
]

HEURISTIC = {
    ("Main Gate",    "Library"):       7,
    ("Main Gate",    "Lab Block"):     9,
    ("Main Gate",    "Auditorium"):   11,
    ("Main Gate",    "Canteen"):       7,
    ("Main Gate",    "Sports Ground"): 9,
    ("Main Gate",    "Hostel A"):      5,
    ("Main Gate",    "Admin Block"):   3,
    ("Admin Block",  "Library"):       4,
    ("Admin Block",  "Lab Block"):     7,
    ("Admin Block",  "Auditorium"):    9,
    ("Admin Block",  "Canteen"):       5,
    ("Admin Block",  "Sports Ground"): 8,
    ("Admin Block",  "Hostel A"):      7,
    ("Library",      "Lab Block"):     3,
    ("Library",      "Auditorium"):    6,
    ("Library",      "Canteen"):       4,
    ("Library",      "Sports Ground"): 7,
    ("Library",      "Hostel A"):      7,
    ("Lab Block",    "Auditorium"):    3,
    ("Lab Block",    "Canteen"):       5,
    ("Lab Block",    "Sports Ground"): 6,
    ("Lab Block",    "Hostel A"):      8,
    ("Auditorium",   "Canteen"):       5,
    ("Auditorium",   "Sports Ground"): 4,
    ("Auditorium",   "Hostel A"):      8,
    ("Canteen",      "Sports Ground"): 5,
    ("Canteen",      "Hostel A"):      4,
    ("Sports Ground","Hostel A"):      6,
}

def get_heuristic(a, b):
    if a == b:
        return 0
    return HEURISTIC.get((a, b), HEURISTIC.get((b, a), 10))

def build_graph(wheelchair=False):
    graph = {loc: [] for loc in LOCATIONS}
    for a, b, dist, time, accessible in EDGES:
        if wheelchair and not accessible:
            continue
        graph[a].append((b, dist, time, accessible))
        graph[b].append((a, dist, time, accessible))
    return graph

# ─────────────────────────────────────────────────────────────────────────────
#  ALGORITHMS (run silently, return path + cost only)
# ─────────────────────────────────────────────────────────────────────────────

def bfs(graph, start, goal):
    """Finds fewest-stop path."""
    queue = deque([(start, [start])])
    visited = set([start])
    while queue:
        current, path = queue.popleft()
        if current == goal:
            return path
        for nb, *_ in graph[current]:
            if nb not in visited:
                visited.add(nb)
                queue.append((nb, path + [nb]))
    return None

def dijkstra_dist(graph, start, goal):
    """Finds shortest distance path."""
    dist = {n: float('inf') for n in LOCATIONS}
    dist[start] = 0
    prev = {}
    pq = [(0, start)]
    visited = set()
    while pq:
        d, u = heapq.heappop(pq)
        if u in visited:
            continue
        visited.add(u)
        for nb, distance, time, _ in graph[u]:
            nd = dist[u] + distance
            if nd < dist[nb]:
                dist[nb] = nd
                prev[nb] = u
                heapq.heappush(pq, (nd, nb))
    if dist[goal] == float('inf'):
        return None, None
    path, cur = [], goal
    while cur:
        path.insert(0, cur)
        cur = prev.get(cur)
    return path, dist[goal]

def dijkstra_time(graph, start, goal):
    """Finds fastest (least time) path."""
    best = {n: float('inf') for n in LOCATIONS}
    best[start] = 0
    prev = {}
    pq = [(0, start)]
    visited = set()
    while pq:
        t, u = heapq.heappop(pq)
        if u in visited:
            continue
        visited.add(u)
        for nb, distance, time, _ in graph[u]:
            nt = best[u] + time
            if nt < best[nb]:
                best[nb] = nt
                prev[nb] = u
                heapq.heappush(pq, (nt, nb))
    if best[goal] == float('inf'):
        return None, None
    path, cur = [], goal
    while cur:
        path.insert(0, cur)
        cur = prev.get(cur)
    return path, best[goal]

def astar(graph, start, goal):
    """Finds optimal path using heuristic guidance."""
    g_score = {n: float('inf') for n in LOCATIONS}
    g_score[start] = 0
    pq = [(get_heuristic(start, goal), 0, start, [start])]
    visited = set()
    while pq:
        f, g, current, path = heapq.heappop(pq)
        if current in visited:
            continue
        visited.add(current)
        if current == goal:
            return path, g
        for nb, distance, time, _ in graph[current]:
            if nb not in visited:
                ng = g + distance
                if ng < g_score[nb]:
                    g_score[nb] = ng
                    heapq.heappush(pq, (ng + get_heuristic(nb, goal), ng, nb, path + [nb]))
    return None, None

# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────────────────

C = {
    "header": "\033[1;36m", "title": "\033[1;33m", "green": "\033[1;32m",
    "red":    "\033[1;31m", "blue":  "\033[1;34m", "dim":   "\033[0;90m",
    "magenta":"\033[1;35m", "reset": "\033[0m",
}
def c(color, text): return f"{C[color]}{text}{C['reset']}"
def div(ch="─", w=58): print(c("dim", ch * w))

def path_cost(graph, path):
    """Return (total_distance, total_time) for a given path."""
    total_dist, total_time = 0, 0
    for i in range(len(path) - 1):
        for nb, dist, time, _ in graph[path[i]]:
            if nb == path[i+1]:
                total_dist += dist
                total_time += time
                break
    return total_dist, total_time

def show_locations():
    print(c("blue", "\n  Campus Locations:"))
    for i, loc in enumerate(LOCATIONS, 1):
        print(f"    {c('dim', str(i) + '.')}  {loc}")
    print()

def pick_location(prompt):
    show_locations()
    while True:
        try:
            idx = int(input(c("title", f"  {prompt} (enter number): ")).strip()) - 1
            if 0 <= idx < len(LOCATIONS):
                return LOCATIONS[idx]
            print(c("red", "  Invalid number, try again."))
        except ValueError:
            print(c("red", "  Please enter a number."))

def pick_yes_no(prompt):
    while True:
        ans = input(c("title", f"  {prompt} (y/n): ")).strip().lower()
        if ans in ('y', 'yes'): return True
        if ans in ('n', 'no'):  return False
        print(c("red", "  Please enter y or n."))

def pick_priority():
    print(c("blue", "\n  Optimise for:"))
    print("    1.  Shortest Distance")
    print("    2.  Fastest Time")
    print("    3.  Fewest Stops")
    while True:
        ans = input(c("title", "  Your choice (1/2/3): ")).strip()
        if ans in ('1','2','3'): return ans
        print(c("red", "  Please enter 1, 2, or 3."))

# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print()
    div("═")
    print(c("header", "    🗺️   INTELLIGENT CAMPUS NAVIGATION ASSISTANT"))
    print(c("dim",    "    Bhavana · Hamsini · Laxmi Kanth  |  CFAI Project"))
    div("═")

    start      = pick_location("Where are you now?")
    goal       = pick_location("Where do you want to go?")
    if start == goal:
        print(c("red", "\n  Start and destination are the same!"))
        return

    wheelchair = pick_yes_no("\n  Need a wheelchair-friendly route?")
    priority   = pick_priority()

    graph = build_graph(wheelchair=wheelchair)

    # Run all algorithms silently and pick result based on priority
    if priority == "1":
        path, _ = dijkstra_dist(graph, start, goal)
        label = "Shortest Distance"
    elif priority == "2":
        path, _ = dijkstra_time(graph, start, goal)
        label = "Fastest Time"
    else:
        path = bfs(graph, start, goal)
        # also run A* for sanity check and pick whichever has fewer stops
        astar_path, _ = astar(graph, start, goal)
        if astar_path and (path is None or len(astar_path) < len(path)):
            path = astar_path
        label = "Fewest Stops"

    # ── OUTPUT ────────────────────────────────────────────────────────────────
    print()
    div("═")
    print(c("green", "  ✅  BEST ROUTE FOUND"))
    div("═")

    if not path:
        print(c("red", "\n  ❌ No route found! " +
                ("Try disabling wheelchair mode — some paths may not be accessible." if wheelchair else "These locations are not connected.")))
        return

    total_dist, total_time = path_cost(graph, path)
    stops = len(path) - 1

    print(c("title", f"\n  From  :  {start}"))
    print(c("title", f"  To    :  {goal}"))
    print(c("dim",   f"  Mode  :  {'Wheelchair Friendly ♿' if wheelchair else 'All Paths'}  |  Optimised for: {label}"))
    print()
    div()

    # Step-by-step directions
    print(c("blue", "  📍 Turn-by-Turn Directions:\n"))
    for i, node in enumerate(path):
        if i == 0:
            icon = "🟢"
            tag  = "  START HERE"
        elif i == len(path) - 1:
            icon = "🏁"
            tag  = "  YOU HAVE ARRIVED"
        else:
            icon = f"  {i}."
            tag  = ""
        print(f"    {icon}  {c('green' if i==0 else ('red' if i==len(path)-1 else 'magenta'), node)}{c('dim', tag)}")

        if i < len(path) - 1:
            # Find edge details
            for nb, dist, time, accessible in graph[node]:
                if nb == path[i+1]:
                    acc = "  ♿ accessible" if accessible else "  ⚠️  stairs/steps"
                    print(c("dim", f"         │  walk {dist} units · ~{time} min{acc}"))
                    print(c("dim",  "         ↓"))
                    break

    div()
    print(c("blue", "\n  📊 Route Summary:\n"))
    print(f"    {'Total Distance':<20}  {c('green', str(total_dist) + ' units')}")
    print(f"    {'Estimated Time':<20}  {c('green', str(total_time) + ' minutes')}")
    print(f"    {'Number of Stops':<20}  {c('green', str(stops))}")
    if wheelchair:
        print(f"    {'Accessibility':<20}  {c('green', '♿ Fully wheelchair friendly')}")

    print()
    div("═")
    print(c("header", "  Happy Walking! 🚶"))
    div("═")
    print()

if __name__ == "__main__":
    main()
