import numpy as np
import matplotlib.pyplot as plt

print("Starting the Local Best Particle Swarm Optimization (LBest PSO)")

# The minimmize the function f(x) = sum(x^2).Minimum is 0 at position (0,0).
def objective_function(x):
    return np.sum(x**2)

# --- PSO Parameters ---
swarm_size = 100
max_iterations = 35
dimensions = 2
w = 0.5      # Inertia weight
c1 = 0.8     # Cognitive coefficient
c2 = 0.9     # Social coefficient
x_min, x_max = -10, 10 # Search space boundaries

class Particle:
    def __init__(self, dimensions):
        self.position = np.random.uniform(x_min, x_max, dimensions)
        self.velocity = np.random.rand(dimensions)
        self.personal_best_position = self.position.copy()
        self.personal_best_fitness = objective_function(self.position)

    def update_velocity(self, local_best_position):
        r1 = np.random.rand(dimensions)
        r2 = np.random.rand(dimensions)
        cognitive_vel = c1 * r1 * (self.personal_best_position - self.position)
        social_vel = c2 * r2 * (local_best_position - self.position)
        self.velocity = w * self.velocity + cognitive_vel + social_vel

    def update_position(self):
        self.position += self.velocity
        # Keep particles within the search space boundaries
        self.position = np.clip(self.position, x_min, x_max)

    def evaluate(self):
        current_fitness = objective_function(self.position)
        if current_fitness < self.personal_best_fitness:
            self.personal_best_fitness = current_fitness
            self.personal_best_position = self.position.copy()


class Swarm:
    def __init__(self, swarm_size, dimensions):
        # store particles in a list
        self.particles = [Particle(dimensions) for _ in range(swarm_size)] 
        self.swarm_size = swarm_size

    def get_local_best_position(self, index):
        # Using a ring topology for the neighborhood (left and right neighbors)
        left_index = (index - 1) % self.swarm_size
        right_index = (index + 1) % self.swarm_size

        neighborhood = [
            self.particles[left_index],
            self.particles[index],
            self.particles[right_index]
        ]
        
        # Find the best particle in the neighborhood based on its personal best fitness
        best_in_neighborhood = min(neighborhood, key=lambda p: p.personal_best_fitness)
        return best_in_neighborhood.personal_best_position

    def optimize(self):
        fig, ax = plt.subplots(figsize=(10, 6))
        plt.ion() # Turn on interactive mode for live plotting

        for i in range(max_iterations):
            # Evaluate and update personal bests for all particles first
            for particle in self.particles:
                particle.evaluate()

            # For each particle, find its local best and update its velocity/position
            for index, particle in enumerate(self.particles):
                local_best_pos = self.get_local_best_position(index)
                particle.update_velocity(local_best_pos) # Update velocity based on local best
                particle.update_position() # Update position based on new velocity

            ax.clear()
            ax.set_xlim([x_min, x_max])
            ax.set_ylim([x_min, x_max])

            # Find the best particle in the current iteration for plotting
            iteration_best_particle = min(self.particles, key=lambda p: p.personal_best_fitness)
            iteration_best_fitness = iteration_best_particle.personal_best_fitness
           
            # Get all current particle positions
            all_positions = np.array([p.position for p in self.particles])
            
            # Get all current local best positions in all the neighborhoods
            local_best_positions = np.array([self.get_local_best_position(index) for index, particle in enumerate(self.particles)])

            ax.set_title(f'Iteration {i+1} |    The Best Swarm Fitness: {iteration_best_fitness:.4f}')

            # Plot all particles as blue dots
            ax.scatter(all_positions[:, 0], all_positions[:, 1], color='blue', alpha=0.6, label='All the Particles')
            
            # Plot all local best particles as red stars
            ax.scatter(local_best_positions[:, 0], local_best_positions[:, 1], color='red', s=100, marker='*', label='Local Best Particles')
            
            ax.legend()
            plt.draw()
            plt.pause(0.1)

        plt.ioff() # Turn off interactive mode

        # Find the Global Best Particle after all iterations
        final_best_particle = min(self.particles, key=lambda p: p.personal_best_fitness)
        print("\nPSO completed!")
        print(f"Best position found: {final_best_particle.personal_best_position}")
        print(f"Best fitness: {final_best_particle.personal_best_fitness}")

        ax.set_title('Final Distribution of Particles')
        plt.show() 

# Main execution
swarm = Swarm(swarm_size, dimensions)
swarm.optimize()