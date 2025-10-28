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
G_original = G
# Cluster nearby nodes and contract them into single representative nodes
def contract_spatial_clusters(G, threshold=0.00012):
    """Group nodes that are within `threshold` (in degrees) of each other and
    return a contracted undirected graph where each cluster becomes a node.
    """
    # build positions array
    node_pos = {n: (d['x'], d['y']) for n, d in G.nodes(data=True)}
    nodes_list = list(node_pos.keys())
    coords = np.array([node_pos[n] for n in nodes_list])

    # protect nodes that are simple chain nodes (degree <= 2) so we don't merge them
    protected = {n for n in G.nodes() if G.degree(n) <= 2}
    visited = set()
    clusters = []
    for i, n in enumerate(nodes_list):
        if n in visited:
            continue
        # keep protected nodes as singletons to preserve neat adjacency structure
        if n in protected:
            clusters.append([n])
            visited.add(n)
            continue
        # grow cluster with single-link (neighbors within threshold)
        cluster = [n]
        visited.add(n)
        queue = [n]
        while queue:
            cur = queue.pop()
            cx, cy = node_pos[cur]
            # compare to all nodes (small graphs, acceptable)
            for m in nodes_list:
                if m in visited:
                    continue
                mx, my = node_pos[m]
                # don't merge protected nodes into clusters
                if m in protected:
                    continue
                if np.hypot(mx - cx, my - cy) <= threshold:
                    visited.add(m)
                    queue.append(m)
                    cluster.append(m)
        clusters.append(cluster)

    # mapping from original node -> representative id
    rep_map = {}
    # use a MultiDiGraph so the contracted graph matches OSMnx expected graph type
    Gc = nx.MultiDiGraph()
    for ci, cluster in enumerate(clusters):
        if len(cluster) == 1:
            rep = cluster[0]
        else:
            rep = f"cluster_{ci}"
        # compute centroid
        xs = [node_pos[n][0] for n in cluster]
        ys = [node_pos[n][1] for n in cluster]
        Gc.add_node(rep, x=float(np.mean(xs)), y=float(np.mean(ys)), members=cluster)
        for n in cluster:
            rep_map[n] = rep

    # add edges between representatives
    for u, v, data in G.edges(data=True):
        ru = rep_map.get(u, u)
        rv = rep_map.get(v, v)
        if ru == rv:
            continue
        length = data.get('length', 1)
        # add an edge between representative nodes (allow multiedges)
        Gc.add_edge(ru, rv, length=length, original_edge=(u, v))

    return Gc, rep_map

# contract with a reasonable threshold (tweakable)
G, rep_map = contract_spatial_clusters(G, threshold=0.00012)
# Ensure contracted graph has CRS (copied from original)
if 'crs' not in G.graph:
    G.graph['crs'] = G_original.graph.get('crs', 'EPSG:4326')
# Try to use OSMnx helper; if networkx graph type causes a keys-related TypeError,
# fall back to manual GeoDataFrame construction using geopandas + shapely.
try:
    nodes, edges = ox.graph_to_gdfs(G)
except TypeError:
    import geopandas as gpd
    from shapely.geometry import Point, LineString
    # build nodes gdf
    nodes_records = []
    for n, data in G.nodes(data=True):
        nodes_records.append({'node': n, 'geometry': Point(data.get('x'), data.get('y'))})
    nodes = gpd.GeoDataFrame(nodes_records).set_index('node')
    # build edges gdf
    edges_records = []
    if G.is_multigraph():
        for u, v, k, data in G.edges(keys=True, data=True):
            geom = LineString([(G.nodes[u]['x'], G.nodes[u]['y']), (G.nodes[v]['x'], G.nodes[v]['y'])])
            rec = {'u': u, 'v': v, 'geometry': geom}
            rec.update({k: v for k, v in data.items()})
            edges_records.append(rec)
    else:
        for u, v, data in G.edges(data=True):
            geom = LineString([(G.nodes[u]['x'], G.nodes[u]['y']), (G.nodes[v]['x'], G.nodes[v]['y'])])
            rec = {'u': u, 'v': v, 'geometry': geom}
            rec.update({k: v for k, v in data.items()})
            edges_records.append(rec)
    edges = gpd.GeoDataFrame(edges_records)
    # set crs if available
    crs_val = G.graph.get('crs', 'EPSG:4326')
    try:
        nodes.set_crs(crs_val, inplace=True)
        edges.set_crs(crs_val, inplace=True)
    except Exception:
        # ignore CRS set failures
        pass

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
start_ref = 40
end_ref = 43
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
