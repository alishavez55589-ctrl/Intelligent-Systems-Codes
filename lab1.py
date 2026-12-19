import tkinter as tk
from tkinter import ttk, messagebox
import heapq
import random
 
# =====================================================================
# 1. GRID & ENVIRONMENT LOGIC
# =====================================================================
class GridMap:
    def __init__(self, width=10, height=10, obstacle_ratio=0.28):
        self.width = width
        self.height = height
        self.obstacles = set()
        self.generate_obstacles(obstacle_ratio)
 
    def generate_obstacles(self, ratio):
        total_cells = self.width * self.height
        num_obstacles = int(total_cells * ratio)
        all_cells = [(x, y) for x in range(self.width) for y in range(self.height)]
        
        # Keep start (0,0) and goal (9,9) clear
        if (0, 0) in all_cells:
            all_cells.remove((0, 0))
        if (self.width - 1, self.height - 1) in all_cells:
            all_cells.remove((self.width - 1, self.height - 1))
        
        self.obstacles = set(random.sample(all_cells, num_obstacles))
 
    def is_valid(self, node):
        x, y = node
        return 0 <= x < self.width and 0 <= y < self.height and node not in self.obstacles
 
    def get_neighbors(self, node):
        x, y = node
        # Strictly 4-directional movement: Up, Down, Left, Right
        directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]
        neighbors = []
        for dx, dy in directions:
            nxt = (x + dx, y + dy)
            if self.is_valid(nxt):
                neighbors.append(nxt)
        return neighbors
 
    def cost(self, u, v):
        if u in self.obstacles or v in self.obstacles:
            return float('inf')
        # Unit cost for adjacent movement (Up, Down, Left, Right)
        return 1.0
 
 
def heuristic(node, goal):
    # Diagonal (Chebyshev) distance heuristic for h(n)
    dx = abs(node[0] - goal[0])
    dy = abs(node[1] - goal[1])
    return max(dx, dy)
 
 
# =====================================================================
# 2. SEARCH ALGORITHMS
# =====================================================================
def run_a_star(grid, start, goal):
    open_set = []
    heapq.heappush(open_set, (0 + heuristic(start, goal), 0, start))
    
    came_from = {}
    g_score = {start: 0}
    node_metrics = {}
 
    # Fully explore reachable grid cells
    while open_set:
        f_curr, g_curr, current = heapq.heappop(open_set)
        
        if current in node_metrics:
            continue
 
        h_curr = heuristic(current, goal)
        node_metrics[current] = {
            'g': round(g_curr, 1),
            'h': round(h_curr, 1),
            'f': round(f_curr, 1)
        }
            
        for neighbor in grid.get_neighbors(current):
            tentative_g = g_score[current] + grid.cost(current, neighbor)
            
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                g_score[neighbor] = tentative_g
                f_score = tentative_g + heuristic(neighbor, goal)
                heapq.heappush(open_set, (f_score, tentative_g, neighbor))
                if neighbor not in came_from or tentative_g < g_score.get(neighbor, float('inf')):
                    came_from[neighbor] = current
 
    # Extract Shortest Path
    path = []
    curr = goal
    if goal in came_from or goal == start:
        while curr:
            path.append(curr)
            curr = came_from.get(curr)
        path.reverse()
        
    return path, node_metrics
 
 
class DStarLite:
    def __init__(self, grid, start, goal):
        self.grid = grid
        self.start = start
        self.goal = goal
        self.km = 0
        self.g = {}
        self.rhs = {}
        self.U = []
        
        for x in range(grid.width):
            for y in range(grid.height):
                node = (x, y)
                self.g[node] = float('inf')
                self.rhs[node] = float('inf')
                
        self.rhs[self.goal] = 0
        heapq.heappush(self.U, (self.calculate_key(self.goal), self.goal))
 
    def calculate_key(self, s):
        min_g_rhs = min(self.g[s], self.rhs[s])
        k1 = min_g_rhs + heuristic(self.start, s) + self.km
        k2 = min_g_rhs
        return (k1, k2)
 
    def update_vertex(self, u):
        if u != self.goal:
            min_rhs = float('inf')
            for neighbor in self.grid.get_neighbors(u):
                min_rhs = min(min_rhs, self.g[neighbor] + self.grid.cost(u, neighbor))
            self.rhs[u] = min_rhs
 
        self.U = [item for item in self.U if item[1] != u]
        heapq.heapify(self.U)
 
        if self.g[u] != self.rhs[u]:
            heapq.heappush(self.U, (self.calculate_key(u), u))
 
    def compute_shortest_path(self):
        while self.U and (self.U[0][0] < self.calculate_key(self.start) or self.rhs[self.start] != self.g[self.start]):
            k_old, u = heapq.heappop(self.U)
            k_new = self.calculate_key(u)
 
            if k_old < k_new:
                heapq.heappush(self.U, (k_new, u))
            elif self.g[u] > self.rhs[u]:
                self.g[u] = self.rhs[u]
                for nxt in self.grid.get_neighbors(u):
                    self.update_vertex(nxt)
            else:
                self.g[u] = float('inf')
                self.update_vertex(u)
                for nxt in self.grid.get_neighbors(u):
                    self.update_vertex(nxt)
 
    def toggle_obstacle_dynamically(self, cell):
        is_adding_obstacle = cell not in self.grid.obstacles
 
        if is_adding_obstacle:
            self.grid.obstacles.add(cell)
            self.g[cell] = float('inf')
            self.rhs[cell] = float('inf')
        else:
            self.grid.obstacles.remove(cell)
 
        self.km += heuristic(self.start, self.start)
        self.update_vertex(cell)
 
        # Update surrounding neighbors for 4-directional grid
        x, y = cell
        directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]
        for dx, dy in directions:
            nbr = (x + dx, y + dy)
            if 0 <= nbr[0] < self.grid.width and 0 <= nbr[1] < self.grid.height:
                self.update_vertex(nbr)
 
        self.compute_shortest_path()
 
    def extract_path(self):
        if self.g[self.start] == float('inf'):
            return []
        
        path = [self.start]
        curr = self.start
        while curr != self.goal:
            best_neighbor = None
            best_cost = float('inf')
            for nxt in self.grid.get_neighbors(curr):
                cost = self.grid.cost(curr, nxt) + self.g[nxt]
                if cost < best_cost:
                    best_cost = cost
                    best_neighbor = nxt
            if not best_neighbor:
                break
            curr = best_neighbor
            path.append(curr)
        return path
 
    def get_full_grid_metrics(self):
        metrics = {}
        for x in range(self.grid.width):
            for y in range(self.grid.height):
                node = (x, y)
                g_val = self.g[node]
                h_val = heuristic(node, self.goal)
                if g_val != float('inf'):
                    metrics[node] = {
                        'g': round(g_val, 1),
                        'h': round(h_val, 1),
                        'f': round(g_val + h_val, 1)
                    }
        return metrics
 
 
# =====================================================================
# 3. INTERACTIVE GUI APPLICATION
# =====================================================================
class PathfindingGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Lab-1: A* & Dynamic D* Lite Visualization")
        self.root.geometry("1000x700")
        
        self.grid_size = 10
        self.cell_size = 60
        self.start = (0, 0)
        self.goal = (9, 9)
        self.grid = GridMap(self.grid_size, self.grid_size, obstacle_ratio=0.28)
        self.dstar_instance = None
        self.active_path = []
        self.cell_metrics = {}
 
        self.setup_ui()
        self.draw_grid()
 
    def setup_ui(self):
        # Grid Canvas now on the left
        canvas_frame = ttk.Frame(self.root, padding="10")
        canvas_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
 
        # Control Panel now on the right
        control_frame = ttk.Frame(self.root, padding="10")
        control_frame.pack(side=tk.RIGHT, fill=tk.Y)
 
        title_lbl = ttk.Label(control_frame, text="Pathfinding Lab-1", font=("Helvetica", 14, "bold"))
        title_lbl.pack(pady=5)
 
        btn_astar = ttk.Button(control_frame, text="▶ Run A* (Static)", command=self.visualize_a_star)
        btn_astar.pack(fill=tk.X, pady=5)
 
        btn_dstar = ttk.Button(control_frame, text="▶ Run D* Lite (Dynamic)", command=self.visualize_d_star)
        btn_dstar.pack(fill=tk.X, pady=5)
 
        btn_gen = ttk.Button(control_frame, text="🎲 New Map (25-30% Obs)", command=self.generate_new_map)
        btn_gen.pack(fill=tk.X, pady=5)
 
        # Queue Study Treeview (Table) — moved up, right after buttons
        lbl_study = ttk.Label(control_frame, text="Queue Analysis Log:", font=("Helvetica", 10, "bold"))
        lbl_study.pack(anchor=tk.W, pady=(10, 2))
 
        columns = ("Node", "g(n)", "h(n)", "f(n)")
        self.tree = ttk.Treeview(control_frame, columns=columns, show="headings", height=15)
        for col in columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=50, anchor=tk.CENTER)
        self.tree.pack(fill=tk.BOTH, expand=True)
 
        # Info label moved to the bottom
        info_lbl = ttk.Label(
            control_frame, 
            text="💡 Click cell to ADD obstacle.\nClick again to REMOVE obstacle.", 
            font=("Helvetica", 9, "italic"),
            justify=tk.LEFT
        )
        info_lbl.pack(pady=10)
 
        self.canvas = tk.Canvas(
            canvas_frame, 
            width=self.grid_size * self.cell_size, 
            height=self.grid_size * self.cell_size, 
            bg="white"
        )
        self.canvas.pack(anchor=tk.CENTER, expand=True)
        self.canvas.bind("<Button-1>", self.on_canvas_click)
 
    def draw_grid(self):
        self.canvas.delete("all")
        for x in range(self.grid_size):
            for y in range(self.grid_size):
                cell = (x, y)
                x1 = x * self.cell_size
                y1 = y * self.cell_size
                x2 = x1 + self.cell_size
                y2 = y1 + self.cell_size
 
                if cell in self.grid.obstacles:
                    color = "#34495E"  # Dark Slate Obstacle
                elif cell in self.active_path and cell != self.start and cell != self.goal:
                    color = "#F1C40F"  # Highlighted Gold Shortest Path
                elif cell in self.cell_metrics and cell != self.start and cell != self.goal:
                    color = "#EBF5FB"  # Soft Light Blue for all processed cells
                elif cell == self.start:
                    color = "#2ECC71"  # Start Green
                elif cell == self.goal:
                    color = "#E74C3C"  # Goal Red
                else:
                    color = "#FFFFFF"  # Unvisited Free Cell
 
                self.canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline="#BDC3C7")
 
                if cell == self.start:
                    self.canvas.create_text(x1 + 30, y1 + 30, text="START", fill="white", font=("Arial", 9, "bold"))
                elif cell == self.goal:
                    self.canvas.create_text(x1 + 30, y1 + 30, text="GOAL", fill="white", font=("Arial", 9, "bold"))
                elif cell not in self.grid.obstacles and cell in self.cell_metrics:
                    m = self.cell_metrics[cell]
                    txt = f"g:{m['g']}\nh:{m['h']}\nf:{m['f']}"
                    text_color = "#1B4F72" if cell in self.active_path else "#2C3E50"
                    self.canvas.create_text(x1 + 30, y1 + 30, text=txt, fill=text_color, font=("Arial", 8))
 
    def on_canvas_click(self, event):
        grid_x = event.x // self.cell_size
        grid_y = event.y // self.cell_size
        clicked_cell = (grid_x, grid_y)
 
        if clicked_cell == self.start or clicked_cell == self.goal:
            return
 
        if self.dstar_instance:
            self.dstar_instance.toggle_obstacle_dynamically(clicked_cell)
            self.active_path = self.dstar_instance.extract_path()
            self.cell_metrics = self.dstar_instance.get_full_grid_metrics()
            self.update_log_table()
        else:
            # Static toggle before search run
            if clicked_cell in self.grid.obstacles:
                self.grid.obstacles.remove(clicked_cell)
            else:
                self.grid.obstacles.add(clicked_cell)
 
        self.draw_grid()
 
    def generate_new_map(self):
        self.grid = GridMap(self.grid_size, self.grid_size, obstacle_ratio=0.28)
        self.dstar_instance = None
        self.active_path = []
        self.cell_metrics = {}
        self.clear_table()
        self.draw_grid()
 
    def clear_table(self):
        for item in self.tree.get_children():
            self.tree.delete(item)
 
    def update_log_table(self):
        self.clear_table()
        for node, m in self.cell_metrics.items():
            self.tree.insert("", tk.END, values=(f"({node[0]},{node[1]})", m['g'], m['h'], m['f']))
 
    def visualize_a_star(self):
        self.dstar_instance = None
        path, metrics = run_a_star(self.grid, self.start, self.goal)
        
        if not path:
            messagebox.showwarning("No Path", "No path available with current obstacles!")
            return
 
        self.cell_metrics = metrics
        self.active_path = path
        self.update_log_table()
        self.draw_grid()
 
    def visualize_d_star(self):
        self.dstar_instance = DStarLite(self.grid, self.start, self.goal)
        self.dstar_instance.compute_shortest_path()
        self.active_path = self.dstar_instance.extract_path()
        self.cell_metrics = self.dstar_instance.get_full_grid_metrics()
 
        if not self.active_path:
            messagebox.showwarning("No Path", "No path available with current obstacles!")
            return
 
        self.update_log_table()
        self.draw_grid()
 
 
# =====================================================================
# 4. ENTRY POINT
# =====================================================================
if __name__ == "__main__":
    root = tk.Tk()
    app = PathfindingGUI(root)
    root.mainloop()
 