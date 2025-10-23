'''
    Ant Colony Optimization (ACO) implementation for pathfinding on a 2D grid.

    Environment:
             2D grid, 
             nest N,
             food source F,
             impasssable obstacles X,
             number of ants,
             pheromone intensity for each cell

    ANTS MOVEMENT:
            start at nest,
            ant either a laden(food carrying) or an unladen ant,
            multiple ants can be in the same cell,
            not move through impassable cells(obstacles),
            bias towards cells with higher pheromone intensity,

    PHEROMONE UPDATE:
            pheromone evaporation,
            pheromone deposit by ants


    ::
    
'''


import numpy as np
import random
import matplotlib.pyplot as plt

# Define grid element codes
EMPTY = 0
NEST = 1
FOOD = 2
OBSTACLE = 3

class Environment:
    def __init__(self, rows, cols, nest_pos, food_positions, obstacle_positions, evaporation_rate=0.1, deposit_amount=1.0):
        self.rows = rows
        self.cols = cols
        self.grid = np.zeros((rows, cols), dtype=int)
        self.pheromone = np.ones((rows, cols)) * 0.1  # Small initial pheromone value
        self.nest_pos = nest_pos
        self.food_positions = food_positions
        self.obstacle_positions = obstacle_positions
        self.evaporation_rate = evaporation_rate
        self.deposit_amount = deposit_amount

        # Place nest
        if not self.is_in_bound(nest_pos):
            raise ValueError(f"Nest position {nest_pos} out of bounds ({rows}, {cols}).")
        self.grid[nest_pos] = NEST

        # Place food sources
        for fp in food_positions:
            if not self.is_in_bound(fp):
                print(f"Warning: Food position {fp} out of bounds. Skipping.")
                continue
            if self.grid[fp] != EMPTY:
                print(f"Warning: Food at {fp} overlaps with existing element. Skipping.")
                continue
            self.grid[fp] = FOOD

        # Place obstacles
        for op in obstacle_positions:
            if not self.is_in_bound(op):
                print(f"Warning: Obstacle at {op} out of bounds. Skipping.")
                continue
            if self.grid[op] != EMPTY:
                print(f"Warning: Obstacle at {op} overlaps with existing element. Skipping.")
                continue
            self.grid[op] = OBSTACLE

        # Ensure a path exists to at least one food source
        if not self._has_path_to_food():
            raise ValueError("No path from nest to any food source.")
        
    # Check if a position is within the grid
    def is_in_bound(self, position):
        return 0 <= position[0] < self.rows and 0 <= position[1] < self.cols


    def _has_path_to_food(self):
        if not self.food_positions:
            return False
        for food_pos in self.food_positions:
            if self._bfs(self.nest_pos, food_pos):
                return True
        return False

    # to ensure that there is always a path from the nest to the food source.
    def _bfs(self, start, end):
        q = [start]
        visited = {start}
        while q:
            pos = q.pop(0)
            if pos == end:
                return True
            for nr, nc in [(pos[0]+1, pos[1]), (pos[0]-1, pos[1]), (pos[0], pos[1]+1), (pos[0], pos[1]-1)]:
                next_pos = (nr, nc)
                if (0 <= nr < self.rows and 0 <= nc < self.cols and 
                    self.grid[nr, nc] != OBSTACLE and next_pos not in visited):
                    visited.add(next_pos)
                    q.append(next_pos)
        return False

    def is_valid_move(self, pos):
        r, c = pos
        return (0 <= r < self.rows and 0 <= c < self.cols and self.grid[r, c] != OBSTACLE)

    def is_food(self, pos):
        return self.grid[pos] == FOOD

    def is_nest(self, pos):
        return pos == self.nest_pos

    def evaporate_pheromones(self):
        self.pheromone *= (1 - self.evaporation_rate)
        self.pheromone = np.clip(self.pheromone, 1e-6, None)

    def deposit_pheromone(self, pos, amount):
        self.pheromone[pos] += amount

    def get_neighbors(self, pos):
        r, c = pos
        candidates = [(r+1, c), (r-1, c), (r, c+1), (r, c-1)]
        return [(nr, nc) for nr, nc in candidates if self.is_valid_move((nr, nc))]

    def plot(self, ax, ants, iteration, best_path=None, best_path_length=float('inf')):
        ax.clear()
        # plotting the pheromone heatmap
        ax.imshow(self.pheromone, cmap='viridis', origin='upper', 
                  extent=[0, self.cols, self.rows, 0], zorder=0)
        
        # Drawing the Grid lines
        ax.set_xticks(np.arange(self.cols + 1))
        ax.set_yticks(np.arange(self.rows + 1))
        ax.grid(True, color='black', linestyle='-', linewidth=0.5)

        # Plot nest, food, obstacles
        for r in range(self.rows):
            for c in range(self.cols):
                if self.grid[r, c] == NEST:
                    ax.add_patch(plt.Rectangle((c, r), 1, 1, facecolor='blue', edgecolor='black', zorder=1))
                    ax.text(c + 0.5, r + 0.5, 'N', ha='center', va='center', color='white', zorder=2)
                elif self.grid[r, c] == FOOD:
                    ax.add_patch(plt.Rectangle((c, r), 1, 1, facecolor='green', edgecolor='black', zorder=1))
                    ax.text(c + 0.5, r + 0.5, 'F', ha='center', va='center', color='white', zorder=2)
                elif self.grid[r, c] == OBSTACLE:
                    ax.add_patch(plt.Rectangle((c, r), 1, 1, facecolor='gray', edgecolor='black', zorder=1))
                    ax.text(c + 0.5, r + 0.5, 'X', ha='center', va='center', color='black', zorder=2)

        # Plot ants, laden (RED), else YELLOW.
        for ant in ants:
            ax.plot(ant.position[1] + 0.5, ant.position[0] + 0.5, 'o', 
                    color='red' if ant.laden else 'yellow', markersize=5, zorder=3)

        # Plot best path
        if best_path:
            path_c = [p[1] + 0.5 for p in best_path]
            path_r = [p[0] + 0.5 for p in best_path]
            ax.plot(path_c, path_r, 'cyan', linestyle='--', linewidth=1.5, zorder=2)

        ax.set_xlim(0, self.cols)
        ax.set_ylim(self.rows, 0)
        ax.set_aspect('equal')
        ax.set_title(f"Iteration {iteration}\nBest Path Length: {best_path_length if best_path_length != float('inf') else 'N/A'}")
        ax.set_xlabel("Column")
        ax.set_ylabel("Row")
    

class Ant:
    def __init__(self, start_pos):
        self.start_pos = start_pos
        self.position = start_pos
        self.laden = False
        self.path = [start_pos]
        self.found_food = False

    # Resetting the ant to the nest.
    def reset(self):
        self.position = self.start_pos
        self.laden = False
        self.path = [self.start_pos]
        self.found_food = False

    def choose_next_move(self, env, alpha=1.0, beta=2.0):
        neighbors = env.get_neighbors(self.position)
        if not neighbors:
            return None

        probabilities = []
        total = 0
        for move in neighbors:
            pheromone = env.pheromone[move] ** alpha
            heuristic = 1.0
            if not self.laden and env.food_positions:
                min_dist = min(abs(move[0] - fp[0]) + abs(move[1] - fp[1]) for fp in env.food_positions)
                heuristic = 1.0 / max(min_dist, 1) if min_dist > 0 else 10.0
            elif self.laden:
                dist = abs(move[0] - env.nest_pos[0]) + abs(move[1] - env.nest_pos[1])
                heuristic = 1.0 / max(dist, 1) if dist > 0 else 10.0
            value = pheromone * (heuristic ** beta)
            probabilities.append(value)
            total += value

        if total == 0:
            return random.choice(neighbors)
        probabilities = [p / total for p in probabilities]
        return random.choices(neighbors, weights=probabilities, k=1)[0]

    def move(self, env, alpha=1.0, beta=2.0):
        next_pos = self.choose_next_move(env, alpha, beta)
        if next_pos is None:
            return None
        self.position = next_pos
        self.path.append(next_pos)
        if not self.laden and env.is_food(next_pos):
            self.laden = True
            self.found_food = True
        elif self.laden and env.is_nest(next_pos):
            self.laden = False
            self.found_food = False
        return next_pos

# Helper method to get the parameters from the user.
def get_user_inputs():
   
    rows = int(input("Grid rows: "))
    cols = int(input("Grid columns: "))
    ants = int(input("Number of ants: "))
    iterations = int(input("Iterations: "))

    # ACO hyperparameters
    alpha = float(input("Alpha (pheromone importance): "))
    beta = float(input("Beta (heuristic importance): "))
    evap = float(input("Evaporation rate (0.0 - 1.0): "))
    deposit = float(input("Pheromone deposit amount: "))

    # Location of the nest
    nest_input = input(f"Enter nest position as 'row col' (0 ≤ row < {rows}, 0 ≤ col < {cols}): ")
    nest = tuple(map(int, nest_input.strip().split()))

    # Food and obstacle setup
    num_food = int(input("Number of food sources: "))
    food = []
    print("Enter food positions as 'row col':")
    for i in range(num_food):
        pos_input = input(f"  Food {i+1}: ")
        r, c = map(int, pos_input.strip().split())
        food.append((r, c))

    num_obs = int(input("Number of obstacles: "))
    obs = []
    print("Enter obstacle positions as 'row col':")
    for i in range(num_obs):
        pos_input = input(f"  Obstacle {i+1}: ")
        r, c = map(int, pos_input.strip().split())
        obs.append((r, c))

    # Randomly assign positions
    # all_positions = [(r, c) for r in range(rows) for c in range(cols)]
    # random.shuffle(all_positions)

    # nest = all_positions.pop()
    # food = [all_positions.pop() for _ in range(min(num_food, len(all_positions)))]
    # obs = [all_positions.pop() for _ in range(min(num_obs, len(all_positions)))]

    print(f"\n The Environment Has the following :")
    print(f"Nest: {nest}")
    print(f"Food: {food}")
    print(f"Obstacles: {obs}")

    return {
        'grid_rows': rows,
        'grid_cols': cols,
        'num_ants': ants,
        'iterations': iterations,
        'alpha': alpha,
        'beta': beta,
        'evaporation_rate': evap,
        'deposit_amount': deposit,
        'nest_pos': nest,
        'food_positions': food,
        'obstacle_positions': obs
    }


# The main execution of the ant colony optimization
def run_aco_pathfinding(
    grid_rows=10, grid_cols=10,
    num_ants=10,
    iterations=50,
    alpha=1.0,
    beta=2.0,
    evaporation_rate=0.1,
    deposit_amount=1.0,
    nest_pos=(0, 0),
    food_positions=[(8, 8)],
    obstacle_positions=[],
):

    # Initialize environment 
    env = Environment(grid_rows, grid_cols, nest_pos, food_positions, obstacle_positions,
                      evaporation_rate=evaporation_rate, deposit_amount=deposit_amount)
    
    # Initialize the ants
    ants = [Ant(nest_pos) for _ in range(num_ants)]

    # Set up plot
    plt.ion()
    fig, ax = plt.subplots(figsize=(6, 6))
    best_path = None
    best_path_length = float('inf')

    print("Starting ACO Pathfinding...")

    for iteration in range(1, iterations + 1):
        for ant in ants:
            ant.reset()

        max_steps = grid_rows * grid_cols * 2
        active_ants = ants[:]
        step = 0

        while active_ants and step < max_steps:
            next_active_ants = []
            for ant in active_ants:
                moved = ant.move(env, alpha, beta)
                if moved is None:
                    continue

                if ant.position != env.nest_pos and ant.found_food and len(ant.path) > 1:
                # if ant.found_food and len(ant.path) >1 :
                    path_len = len(ant.path) - 1
                    if path_len < best_path_length:
                        best_path_length = path_len
                        best_path = ant.path.copy()
                        print(f"Iteration {iteration}: New best path length: {best_path_length}")

                    for pos in ant.path:
                        env.deposit_pheromone(pos, deposit_amount / path_len)

                    ant.reset()
                    next_active_ants.append(ant)
                else:
                    next_active_ants.append(ant)
            
            active_ants = next_active_ants
            step += 1

        env.evaporate_pheromones()
        env.plot(ax, ants, iteration, best_path, best_path_length)
        plt.draw()
        plt.pause(0.1)

    plt.ioff()
    print("ACO Pathfinding completed.")
    if best_path:
        print(f"Best Path: {best_path}")
        print(f"Best Path Length: {best_path_length} steps")
    else:
        print("No path found from nest to food and back.")
    
    plt.show()
    return best_path, best_path_length

if __name__ == "__main__":

    random.seed(42)

    try:
        inputs = get_user_inputs()
        run_aco_pathfinding(**inputs)
       
    except ValueError as e :
        print(f"Error {e}")
    except Exception as e:
        print(f"Error {e}. Please enter valid data")