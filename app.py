import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from agent import DeliveryAgent

st.set_page_config(page_title="Smart Delivery Route AI Agent", layout="wide")
st.title("Smart Delivery Route AI Agent (A* Search)")
st.markdown("An intelligent agent that navigates a city grid to find the **lowest-cost route** from a warehouse to a customer while avoiding roadblocks and heavy traffic.")

# Sidebar Controls
st.sidebar.header("Environment Settings")
grid_size = st.sidebar.slider("City Grid Size", min_value=8, max_value=20, value=12)
obstacle_prob = st.sidebar.slider("Roadblock Density (%)", 5, 35, 20) / 100.0
traffic_prob = st.sidebar.slider("Traffic Jam Density (%)", 5, 40, 20) / 100.0

def generate_city(size, obs_p, traf_p):
    grid = np.zeros((size, size), dtype=int)
    for r in range(size):
        for c in range(size):
            rand = np.random.rand()
            if rand < obs_p:
                grid[r][c] = 2  # Obstacle
            elif rand < obs_p + traf_p:
                grid[r][c] = 1  # Traffic
    grid[0][0] = 0              # Start (Warehouse)
    grid[size-1][size-1] = 0    # Goal (Customer)
    return grid

if "grid" not in st.session_state or st.sidebar.button("Generate New City Map"):
    st.session_state.grid = generate_city(grid_size, obstacle_prob, traffic_prob)
    st.session_state.path = None

grid = st.session_state.grid
start = (0, 0)
goal = (grid.shape[0] - 1, grid.shape[1] - 1)

# Run Agent
if st.button("Run AI Delivery Agent", type="primary"):
    agent = DeliveryAgent(grid)
    path, total_cost, explored = agent.find_optimal_route(start, goal)
    st.session_state.path = path
    st.session_state.cost = total_cost
    st.session_state.explored = explored

# Display Metrics
if st.session_state.get("path") is not None:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Status", "Route Found")
    col2.metric("Steps Taken", len(st.session_state.path) - 1)
    col3.metric("Total Route Cost", st.session_state.cost)
    col4.metric("Nodes Explored", st.session_state.explored)
elif "explored" in st.session_state and st.session_state.path is None:
    st.error("No valid route found! Roadblocks are completely blocking the destination. Try generating a new map.")

# Plot City Grid
fig, ax = plt.subplots(figsize=(7, 7))
color_map = {0: [0.95, 0.95, 0.95], 1: [1.0, 0.8, 0.4], 2: [0.2, 0.2, 0.2]}
rgb_grid = np.zeros((grid.shape[0], grid.shape[1], 3))

for r in range(grid.shape[0]):
    for c in range(grid.shape[1]):
        rgb_grid[r, c] = color_map[grid[r, c]]

ax.imshow(rgb_grid)

# Draw Gridlines
ax.set_xticks(np.arange(-0.5, grid.shape[1], 1), minor=True)
ax.set_yticks(np.arange(-0.5, grid.shape[0], 1), minor=True)
ax.grid(which="minor", color="gray", linestyle="-", linewidth=0.5)
ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)

# Plot Start & Goal
ax.plot(start[1], start[0], marker="s", markersize=14, color="green", label="Warehouse (Start)")
ax.plot(goal[1], goal[0], marker="*", markersize=18, color="red", label="Customer (Goal)")

# Plot Optimal Path
if st.session_state.get("path"):
    path_r = [p[0] for p in st.session_state.path]
    path_c = [p[1] for p in st.session_state.path]
    ax.plot(path_c, path_r, color="blue", linewidth=3, marker="o", markersize=5)

# Legend
legend_patches = [
    mpatches.Patch(color=[0.95, 0.95, 0.95], label="Open Road (Cost: 1)"),
    mpatches.Patch(color=[1.0, 0.8, 0.4], label="Heavy Traffic (Cost: 5)"),
    mpatches.Patch(color=[0.2, 0.2, 0.2], label="Roadblock (Impassable)"),
    mpatches.Patch(color="green", label="Warehouse (Start)"),
    mpatches.Patch(color="red", label="Customer (Goal)"),
    mpatches.Patch(color="blue", label="Optimal A* Route"),
]
ax.legend(handles=legend_patches, bbox_to_anchor=(1.05, 1), loc="upper left")
st.pyplot(fig)