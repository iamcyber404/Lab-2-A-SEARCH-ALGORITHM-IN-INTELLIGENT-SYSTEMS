import heapq
import matplotlib.pyplot as plt

graph = {
    'A': {'B': 1, 'C': 3},
    'B': {'A': 1, 'C': 1, 'D': 3},
    'C': {'A': 3, 'B': 1, 'D': 1, 'E': 5},
    'D': {'B': 3, 'C': 1, 'E': 2},
    'E': {'C': 5, 'D': 2}
}

heuristics = {
    "zero":        {'A': 0, 'B': 0, 'C': 0, 'D': 0, 'E': 0},
    "optimistic":  {'A': 7, 'B': 6, 'C': 2, 'D': 1, 'E': 0},
    "overestimate":{'A':12, 'B':10, 'C': 5, 'D': 3, 'E': 0}
}

def a_star_search(graph, start, goal, heuristic):
    open_list = [(heuristic[start], start, [start], 0)]
    visited = set()
    nodes_expanded = []
    while open_list:
        f, current, path, g = heapq.heappop(open_list)
        nodes_expanded.append(current)
        if current == goal:
            return path, g, nodes_expanded
        if current in visited:
            continue
        visited.add(current)
        for neighbor, cost in graph[current].items():
            if neighbor not in visited:
                g_new = g + cost
                f_new = g_new + heuristic[neighbor]
                heapq.heappush(open_list, (f_new, neighbor, path + [neighbor], g_new))
    return None, float('inf'), nodes_expanded

def dijkstra(graph, start, goal):
    open_list = [(0, start, [start])]
    visited = set()
    nodes_expanded = []
    while open_list:
        g, current, path = heapq.heappop(open_list)
        nodes_expanded.append(current)
        if current == goal:
            return path, g, nodes_expanded
        if current in visited:
            continue
        visited.add(current)
        for neighbor, cost in graph[current].items():
            if neighbor not in visited:
                g_new = g + cost
                heapq.heappush(open_list, (g_new, neighbor, path + [neighbor]))
    return None, float('inf'), nodes_expanded

def greedy_best_first(graph, start, goal, heuristic):
    open_list = [(heuristic[start], start, [start], 0)]
    visited = set()
    nodes_expanded = []
    while open_list:
        h, current, path, g = heapq.heappop(open_list)
        nodes_expanded.append(current)
        if current == goal:
            return path, g, nodes_expanded
        if current in visited:
            continue
        visited.add(current)
        for neighbor, cost in graph[current].items():
            if neighbor not in visited:
                heapq.heappush(open_list, (heuristic[neighbor], neighbor, path + [neighbor], g + cost))
    return None, float('inf'), nodes_expanded

# Step 1 & 2
print("\n--- Step 1 & 2: A* with different heuristics ---")
for name, h in heuristics.items():
    path, cost, expanded = a_star_search(graph, 'A', 'E', h)
    print(f"Heuristic: {name:12} | Path: {path} | Cost: {cost} | Nodes expanded: {len(expanded)}")

# Step 3
print("\n--- Step 3: Compare Algorithms ---")
path_a, cost_a, exp_a = a_star_search(graph, 'A', 'E', heuristics["optimistic"])
path_d, cost_d, exp_d = dijkstra(graph, 'A', 'E')
path_g, cost_g, exp_g = greedy_best_first(graph, 'A', 'E', heuristics["optimistic"])

print(f"A*:                 {path_a} | Cost: {cost_a} | Expanded: {len(exp_a)}")
print(f"Dijkstra's:         {path_d} | Cost: {cost_d} | Expanded: {len(exp_d)}")
print(f"Greedy Best-First:  {path_g} | Cost: {cost_g} | Expanded: {len(exp_g)}")

# Step 4
pos = {'A': (0, 2), 'B': (1, 3), 'C': (1, 1), 'D': (2, 2), 'E': (3, 2)}

def plot_path(ax, nodes, path, color, marker):
    for node in nodes:
        ax.scatter(*pos[node], c=color, marker=marker, s=150)
    for i in range(len(path)-1):
        x_values = [pos[path[i]][0], pos[path[i+1]][0]]
        y_values = [pos[path[i]][1], pos[path[i+1]][1]]
        ax.plot(x_values, y_values, c=color, linewidth=2)

fig, ax = plt.subplots()
plot_path(ax, exp_a, path_a, 'blue', 'o')
plot_path(ax, exp_d, path_d, 'green', 's')
plot_path(ax, exp_g, path_g, 'red', '^')

for node, (x, y) in pos.items():
    ax.text(x, y+0.1, node, ha='center', fontsize=12)

ax.set_title("Step 4: Visualization of Explored Nodes and Paths")
ax.axis('off')
plt.show()