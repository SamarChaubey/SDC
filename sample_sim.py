import plotly.io as pio
pio.renderers.default = "browser"
import osmnx as ox
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import contextily as ctx
import numpy as np
import random
import plotly.graph_objects as go

# 1. Load MUJ campus graph
G = ox.graph_from_place("Manipal University Jaipur, Rajasthan, India", network_type="walk")
nodes, edges = ox.graph_to_gdfs(G)

# --- Interactive Plotly Node Reference Map ---
fig_plotly = go.Figure()

# Draw edges
for _, row in edges.iterrows():
    x, y = map(list, row.geometry.xy)
    fig_plotly.add_trace(go.Scatter(
        x=x, y=y, mode="lines",
        line=dict(color="gray", width=1),
        hoverinfo="none"  # don't clutter hover with edge info
    ))

# Build node_number_map
node_number_map = {}
node_x = []
node_y = []
node_labels = []

for idx, (node, data) in enumerate(G.nodes(data=True), 1):
    node_number_map[idx] = node
    node_x.append(data["x"])
    node_y.append(data["y"])
    node_labels.append(str(idx))  # reference number, not raw ID

# Add nodes with visible labels (reference numbers)
fig_plotly.add_trace(go.Scatter(
    x=node_x, y=node_y,
    mode="markers+text",
    text=node_labels,
    textposition="top center",
    marker=dict(size=6, color="blue"),
    textfont=dict(size=8, color="purple"),
    hovertext=[f"Ref {i}: NodeID {node_number_map[i]}" for i in node_number_map],
    hoverinfo="text"
))

fig_plotly.update_layout(
    title="Node Reference Map (Interactive)",
    showlegend=False,
    width=800, height=800
)

# Show interactive map
fig_plotly.show()

# --- Walking Simulation on Static Map (Matplotlib) ---

# Add basemap for realism
fig, ax = plt.subplots(figsize=(12, 12))
edges.plot(ax=ax, linewidth=1, edgecolor="black", alpha=0.7, zorder=1)
nodes.plot(ax=ax, markersize=5, color="blue", alpha=0.7, zorder=2)
ctx.add_basemap(ax, crs=edges.crs.to_string(), source=ctx.providers.OpenStreetMap.Mapnik)
ax.set_title("Campus Civic Sandbox - MUJ Walking Simulation", fontsize=16)

# Pick start/end from reference numbers
start_ref = 67
end_ref = 72
num_agents = 8
nodes_list = list(G.nodes)

start = node_number_map.get(start_ref, nodes_list[0])
end = node_number_map.get(end_ref, nodes_list[-1])

print(f"Start node ref {start_ref}: node ID {start}")
print(f"End node ref {end_ref}: node ID {end}")

# Random walk generator
def random_walk(G, start, end, max_steps=100):
    path = [start]
    current = start
    steps = 0
    visited = set([start])
    while current != end and steps < max_steps:
        neighbors = [n for n in G.neighbors(current) if n not in visited]
        if not neighbors:
            break
        next_node = random.choice(neighbors)
        path.append(next_node)
        visited.add(next_node)
        current = next_node
        steps += 1
    return path if current == end else None

# Build paths
paths = []
for _ in range(num_agents):
    walk = None
    attempts = 0
    while walk is None and attempts < 20:
        walk = random_walk(G, start, end, max_steps=100)
        attempts += 1
    if walk:
        paths.append(walk)

# Convert to xy coords
paths_coords = [[(G.nodes[n]['x'], G.nodes[n]['y']) for n in path] for path in paths]

# Scatter points for agents
scat = ax.scatter([], [], c="red", s=60, zorder=3)

def init():
    scat.set_offsets(np.empty((0, 2)))
    return scat,

def update(frame):
    positions = []
    for coords in paths_coords:
        idx = min(frame, len(coords) - 1)
        positions.append(coords[idx])
    scat.set_offsets(positions)
    return scat,

ani = animation.FuncAnimation(fig, update, frames=200, init_func=init,
                              interval=100, blit=True, repeat=True)

plt.show()
