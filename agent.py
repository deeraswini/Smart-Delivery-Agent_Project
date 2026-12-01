import heapq

class DeliveryAgent:
    """
    A Goal-Based / Utility-Based AI Agent that uses the A* Search Algorithm
    to find the optimal delivery route in a grid environment with obstacles and traffic.
    """
    def __init__(self, grid):
        self.grid = grid
        self.rows = len(grid)
        self.cols = len(grid[0])
        # Cell types: 0 = Open Road (cost 1), 1 = Traffic (cost 5), 2 = Obstacle (impassable)
        self.terrain_costs = {0: 1, 1: 5}

    def heuristic(self, a, b):
        """Manhattan distance heuristic for 4-directional grid movement."""
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def get_neighbors(self, node):
        """Perceives valid adjacent cells (Up, Down, Left, Right)."""
        r, c = node
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        neighbors = []
        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols:
                if self.grid[nr][nc] != 2:  # Ignore obstacles
                    neighbors.append((nr, nc))
        return neighbors

    def find_optimal_route(self, start, goal):
        """Executes A* Search to find the lowest-cost path from start to goal."""
        open_set = []
        heapq.heappush(open_set, (0, 0, start))  # (f_score, g_score, node)

        came_from = {}
        g_score = {start: 0}
        nodes_explored = 0

        while open_set:
            _, current_g, current = heapq.heappop(open_set)
            nodes_explored += 1

            if current == goal:
                # Reconstruct optimal path
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start)
                path.reverse()
                return path, current_g, nodes_explored

            for neighbor in self.get_neighbors(current):
                cell_type = self.grid[neighbor[0]][neighbor[1]]
                step_cost = self.terrain_costs.get(cell_type, 1)
                tentative_g = current_g + step_cost

                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score = tentative_g + self.heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score, tentative_g, neighbor))

        return None, float('inf'), nodes_explored  # No path found