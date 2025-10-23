"""
    L-Triomino (L, l) Tiling using Islands.
"""

import numpy as np
import random
import matplotlib.pyplot as plt
from matplotlib import colors
import networkx as nx

import config

class Individual:
    """Represents an evolving individual(island)."""
    def __init__(self, genome):
        """Initialize with a genome (list of (row, col, shape_key) tuples)."""
        self.genome = genome  # list of triomino placements[(row, col, shape_key), ...]
        self.fitness = None # Number of cells filled
        self.board = None # 2D numpy array of the board after placement


class Evolution:
    """Manages islands based on genetic algorithm for triomino tiling."""
    def __init__(self, cfg):
        """Initialize with configuration dictionary."""
        self.evolution_config = cfg["evolution"]
        self.grid_config = cfg["grid"]

        # Evolution parameters
        self.population_size = self.evolution_config["population_size"]
        self.num_islands = self.evolution_config["islands"]
        self.mutation_rates = self.evolution_config["mutation_rates"]
        self.generations = self.evolution_config["generations"]
        self.migration_probability = self.evolution_config["migration_prob"]
        self.migration_interval = self.evolution_config["migration_interval"]
        self.topology = self.evolution_config["topology"]

        # Grid parameters
        self.grid_size = self.grid_config["size"]
        self.obstacles = self.grid_config["obstacles"]
        self.total_free_cells = self.grid_size ** 2 - len(self.obstacles) # Total cells minus obstacles

        # Shape keys for triominoes
        self.shape_keys = list(config.triomino_shapes.keys())
        if not self.shape_keys:
            raise ValueError("No shapes defined in config.triomino_shapes")

        # Island topology adjacency list
        self.adj = self._parse_topology(self.topology, self.num_islands)

        self.populations = []

        for _ in range(self.num_islands):
            island_population = []
            for _ in range(self.population_size):
                island_population.append(self._random_individual())
            self.populations.append(island_population)


    def _parse_topology(self, topology, num_islands):
        """Parse topology into adjacency list."""
        if topology == "ring": # connect individual i to left individual (i-1) and right individual (i+1)
            return [[(i - 1) % num_islands, (i + 1) % num_islands] for i in range(num_islands)]
        if topology == "fully_connected":
            return [[j for j in range(num_islands) if j != i] for i in range(num_islands)]
        return topology

    def _random_individual(self):
        """Create a random individual with 1-10 triominoes."""
        genome = []
        num_triominoes = random.randint(1, 10)
    
        for _ in range(num_triominoes):
            row = random.randint(0, self.grid_size - 1)
            col = random.randint(0, self.grid_size - 1)
            shape = random.choice(self.shape_keys)
            genome.append((row, col, shape))
    
        return Individual(genome)


    def can_place(self, board, row, col, shape_key):
        """Check if triomino can be placed at (row, col)."""
        n = board.shape[0]
        if shape_key not in config.triomino_shapes:
            return False, []
        cells = []
        for dr, dc in config.triomino_shapes[shape_key]:
            r, c = row + dr, col + dc
            # check bounds and if cell is free
            if not (0 <= r < n and 0 <= c < n) or board[r, c] != 0:
                return False, []
            cells.append((r, c))
        return True, cells

    def evaluate(self, individual: Individual):
        """Evaluate fitness by attempting to place triominoes in genome order."""
        n = self.grid_size
        board = np.zeros((n, n), dtype=int)
        for r, c in self.obstacles:
            board[r, c] = -1

        tile_id = 1
        for row, col, shape_key in individual.genome:
            ok, cells = self.can_place(board, row, col, shape_key)
            if ok:
                for rr, cc in cells:
                    board[rr, cc] = tile_id
                tile_id += 1

        individual.fitness = np.sum(board > 0)
        individual.board = board
        return individual.fitness

    def mutate(self, individual: Individual, rate: float):
        """Mutate genome, modify position/shape, grow, or shrink."""
        new_genome = individual.genome.copy()
        for i in range(len(new_genome)):
            if random.random() < rate:
                # Modify: Change row, col, or shape
                new_genome[i] = (
                    random.randint(0, self.grid_size - 1),
                    random.randint(0, self.grid_size - 1),
                    random.choice(self.shape_keys)
                )

        # Add a new triomino with probability rate
        if random.random() < rate:
            new_genome.append((
                random.randint(0, self.grid_size - 1),
                random.randint(0, self.grid_size - 1),
                random.choice(self.shape_keys)
            ))

        # Remove a random triomino with probability rate
        if len(new_genome) > 1 and random.random() < rate:
            new_genome.pop(random.randint(0, len(new_genome) - 1))

        return Individual(new_genome)

    def crossover(self, parent1: Individual, parent2: Individual):
        """Single point crossover on genomes, handling different lengths."""
        len1, len2 = len(parent1.genome), len(parent2.genome)
        min_len = min(len1, len2)
        if min_len == 0:
            return self._random_individual()

        point = random.randint(0, min_len - 1)
        if random.random() < 0.5:
            new_genome = parent1.genome[:point] + parent2.genome[point:]
        else:
            new_genome = parent2.genome[:point] + parent1.genome[point:]
        return Individual(new_genome)

    def select_top(self, population, ratio=0.1):
        """Pick the best individuals (elites)."""
        # Filter out individuals with None fitness
        evaluated_population = [ind for ind in population if ind.fitness is not None]
        if not evaluated_population:
            return []

        # How many elites to keep
        k = max(1, int(len(evaluated_population) * ratio))

        # Sort population from best to worst
        sorted_pop = sorted(evaluated_population, key=lambda ind: ind.fitness, reverse=True)

        # Return only the top k
        return sorted_pop[:k]


    def select_worst_index(self, population):
        """Find the index of the worst-performing individual."""
        # Filter out individuals with None fitness
        evaluated_population = [ind for ind in population if ind.fitness is not None]
        if not evaluated_population:
            # If all are None, return the first one to be replaced
            return 0
        fitnesses = np.array([ind.fitness for ind in evaluated_population])
        # Find index in the original population
        worst_fitness = np.min(fitnesses)
        for i, ind in enumerate(population):
            if ind.fitness == worst_fitness:
                return i
        return 0


    def migrate(self):
        """Migrate best individuals between islands to neighbors."""
        for island_idx in range(self.num_islands):
            # Ensure fitness is evaluated for the island before migration
            for individual in self.populations[island_idx]:
                if individual.fitness is None:
                    self.evaluate(individual)
            
            # Get the best individual from the current island
            top_individuals = self.select_top(self.populations[island_idx], ratio=1.0)
            if not top_individuals:
                continue
            best_individual = top_individuals[0]

            # Attempt migration to each neighboring island
            for neighbor_idx in self.adj[island_idx]:
                if np.random.rand() < self.migration_probability:
                    # Evaluate neighbor population before finding worst
                    for individual in self.populations[neighbor_idx]:
                        if individual.fitness is None:
                            self.evaluate(individual)
                    
                    # Find the worst individual in the neighbor island
                    worst_individual_idx = self.select_worst_index(self.populations[neighbor_idx])

                    # Replace worst with a copy of the best individual
                    self.populations[neighbor_idx][worst_individual_idx] = Individual(best_individual.genome.copy())
                    self.populations[neighbor_idx][worst_individual_idx].fitness = best_individual.fitness
                    self.populations[neighbor_idx][worst_individual_idx].board = best_individual.board


    def plot_board(self, board, title="Board"):
        """Visualize the tiled board with Matplotlib."""
        # Prepare a custom colormap: white=empty, black=obstacle, then colors for tiles
        cmap_base = plt.get_cmap("tab20")
        unique_vals = np.unique(board)
    
        # Start with white (empty) and black (obstacle)
        colors_list = [(1, 1, 1), (0, 0, 0)]
    
        # Add colors for positive tile IDs
        tile_ids = unique_vals[unique_vals > 0]
        colors_list += [cmap_base(i % 20) for i in range(len(tile_ids))]
    
        cmap_custom = colors.ListedColormap(colors_list)
    
        # Remap board values to colormap indices
        remap = np.zeros_like(board, dtype=int)
        remap[board == -1] = 1  # obstacles
        for idx, tile_id in enumerate(tile_ids):
            remap[board == tile_id] = idx + 2  # +2 since 0=empty, 1=obstacle

        # Ploting
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(remap, cmap=cmap_custom, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title)
        plt.show()


    def plot_topology(self):
        """Visualize island graph topology with NetworkX."""
        G = nx.Graph()
        for i in range(self.num_islands):
            G.add_node(i)
        for i, neighbors in enumerate(self.adj):
            for j in neighbors:
                G.add_edge(i, j)
        plt.figure(figsize=(8, 8))
        nx.draw_circular(G, with_labels=True, node_color="lightblue", edge_color="gray")
        plt.title("Island Topology (Ring)")
        plt.show()

    def plot_fitness_history(self, avg_hist, max_hist):
        """Plot average and max fitness over generations."""
        plt.figure(figsize=(8, 6))
        plt.plot(avg_hist, label="Average Fitness")
        plt.plot(max_hist, label="Max Fitness")
        plt.xlabel("Generation")
        plt.ylabel("Fitness")
        plt.legend()
        plt.title("Fitness Over Generations")
        plt.show()

    def run(self):
        """Run the island-based genetic algorithm."""
    
        # Visualize islands and their connections
        self.plot_topology()

        avg_fitness_history, max_fitness_history = [], []
        stagnation_counter = 0
        prev_best_fitness = 0

        for generation in range(self.generations):

            # Evaluating and evolving each island
            for island_idx in range(self.num_islands):
            
                # Evaluate individuals if not already done
                for individual in self.populations[island_idx]:
                
                    if individual.fitness is None:
                        self.evaluate(individual)

                # Evolve next generation
                elites = self.select_top(self.populations[island_idx])
                if not elites:
                    continue # Skip if no elites found, prevents errors
                new_population = [Individual(elite.genome.copy()) for elite in elites]

                while len(new_population) < self.population_size:
                
                    if len(elites) >= 2 and np.random.rand() < 0.5:  # Crossover
                        parent1, parent2 = random.sample(elites, 2)
                        child = self.crossover(parent1, parent2)
                    else:
                        # Mutate
                        parent = random.choice(elites)
                        child = self.mutate(parent, self.mutation_rates[island_idx])

                    self.evaluate(child)
                    new_population.append(child)

                self.populations[island_idx] = new_population

            # Migrate between islands
            if self.num_islands > 1 and generation % self.migration_interval == 0:
                self.migrate()

            # statistics
            all_fitnesses = [
                ind.fitness for pop in self.populations for ind in pop if ind.fitness is not None
            ]

            avg_fitness = np.mean(all_fitnesses) if all_fitnesses else 0.0
            best_fitness = max(all_fitnesses) if all_fitnesses else 0

            avg_fitness_history.append(avg_fitness)
            max_fitness_history.append(best_fitness)

            print(f"Generation {generation:04d} | Avg {avg_fitness:.2f} | Best {best_fitness}")

            # Stopping criteria
            if best_fitness >= self.total_free_cells:
                print("Perfect tiling found!")
                break

            if best_fitness > prev_best_fitness:
                stagnation_counter = 0
                prev_best_fitness = best_fitness
            else:
                stagnation_counter += 1
                if stagnation_counter >= 200:
                    print("Stopping the Iteration because there is No improvement in 200 generations.")
                    break

        # Final outputs
    
        all_individuals = [ind for pop in self.populations for ind in pop if ind.fitness is not None]

        # Pick the one with the highest fitness
        if all_individuals:
            best_individual = max(all_individuals, key=lambda ind: ind.fitness)
            print(f"Final best fitness: {best_individual.fitness}")
            self.plot_board(best_individual.board, f"Final Best ({best_individual.fitness})")
        else:
            print("No individuals with evaluated fitness found.")
        self.plot_fitness_history(avg_fitness_history, max_fitness_history)


def main():

    cfg = {
        "grid": config.grid,
        "evolution": config.evolution
    }
    
    generations = config.evolution.get("generations")
    cfg["evolution"]["generations"] = generations

    evo = Evolution(cfg)
    evo.run()


if __name__ == "__main__":
    main()