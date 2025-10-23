import numpy as np
import matplotlib.pyplot as plt

def euclidean_distance(a, b):
    # computing the euclidean distance between 2 points or array of points
    return np.linalg.norm(a - b, axis=-1)

def point_in_sphere(point, center, radius):
    # returns True if a point is inside a sphere
    return euclidean_distance(point, center) < radius

def affinity(center, point, radius):
    # affinity: how close the point is to the sphere's center
    dist = euclidean_distance(center, point)
    if dist >= radius:
        return 0.0
    return 1.0 - (dist / radius)

def spheres_overlap(c1, r1, c2, r2):
    # returns True if 2 spheres intersect
    return euclidean_distance(c1, c2) < (r1 + r2)

def overlap_amount(c1, r1, c2, r2):
    # returns the amount of overlap between two spheres
    d = euclidean_distance(c1, c2)
    return max(0.0, r1 + r2 - d)

def generate_self_set(num_clusters, points_per_cluster, cluster_spread=1.0, space_size=10):
    # Generating clusters of points in 3D space
    centers = np.random.uniform(0, space_size, size=(num_clusters, 3))
    points = []
    for c in centers:
        cluster_points = np.random.normal(loc=c, scale=cluster_spread, size=(points_per_cluster, 3))
        points.append(cluster_points)
    return np.vstack(points), centers

def generate_lymphocytes(num_lymphocytes, space_size=10, initial_radius=1.0):
    # Randomly initialize lymphocyte spheres in the space
    centers = np.random.uniform(0, space_size, size=(num_lymphocytes, 3))
    radii = np.full(num_lymphocytes, initial_radius)
    return centers, radii

def negative_selection(
    self_points,
    num_lymphocytes=10,
    initial_radius=1.0,
    max_radius=4.0,
    min_radius=0.5,
    max_iterations=100,
    overlap_threshold=0.0,
    space_size=10
):
    # The Objective is to position spheres to avoid self-set points and minimize sphere overlaps also modifying the radii of lymphocyte's spheres
    centers, radii = generate_lymphocytes(num_lymphocytes, space_size, initial_radius)
    history = []

    prev_total_overlap = 888888888888888888888
    no_improvement_count = 0
    max_no_improvement = 5 # Number of No-Improvement stages


    for iteration in range(max_iterations):
        # Moving spheres away from self-points if they overlap
        for i in range(len(centers)):
            dists = euclidean_distance(self_points, centers[i])
            min_dist = np.min(dists)
            if min_dist < radii[i]:
                # Find the nearest self-point
                nearest_idx = np.argmin(dists)
                nearest_point = self_points[nearest_idx]
                # Move sphere away from nearest self-point
                direction = centers[i] - nearest_point
                if np.linalg.norm(direction) == 0:
                    direction = np.random.randn(3)
                direction = direction / np.linalg.norm(direction)

                # Moving to eliminate overlap
                move_dist = radii[i] - min_dist + 1e-3
                centers[i] += direction * move_dist
                # print(f"Lymphocyte {i} moved away from self-point by {move_dist:.4f}")

        # Minimize overlap between spheres until no overlap remains
        overlap_resolved = False
        while not overlap_resolved:
            # Fixing the overlap by checking a pair of spheres
            overlap_resolved = True
            for i in range(len(centers)):
                for j in range(i+1, len(centers)):
                    overlap = overlap_amount(centers[i], radii[i], centers[j], radii[j])
                    if overlap > overlap_threshold:
                        overlap_resolved = False
                        direction = centers[i] - centers[j]
                        if np.linalg.norm(direction) == 0:
                            direction = np.random.randn(3)
                        direction = direction / np.linalg.norm(direction)
                        move_dist = overlap / 2 + 1e-3
                        centers[i] += direction * move_dist
                        centers[j] -= direction * move_dist


        # Adjusting the radii based on distance to nearest self-point
        for i in range(len(centers)):
            dists = euclidean_distance(self_points, centers[i])
            min_dist = np.min(dists)
            # Set radius to just below the nearest self-point, clamped between min and max
            radii[i] = min(max(min_dist - 0.01, min_radius), max_radius)
            # print(f"Lymphocyte sphere {i}: radius = {radii[i]:.4f}")

        # Save history for visualizations
        history.append((centers.copy(), radii.copy()))

        # Stopping conditions: no sphere contains any self-point and minimal sphere overlaps
        total_overlap = 0.0
        self_overlap = False
        for i in range(len(centers)):
            if np.any(euclidean_distance(self_points, centers[i]) < radii[i]):
                self_overlap = True
            for j in range(i+1, len(centers)):
                total_overlap += overlap_amount(centers[i], radii[i], centers[j], radii[j])

        # Track improvement
        if abs(total_overlap - prev_total_overlap) < 1e-6:
            no_improvement_count += 1
        else:
            no_improvement_count = 0
        prev_total_overlap = total_overlap

        avg_radius = np.mean(radii)
        print(f"Iteration {iteration+1}: {len(centers)} spheres, total overlap: {total_overlap:.4f}, self-overlap: {self_overlap}, no_improvement_count: {no_improvement_count}, average radius: {avg_radius:.4f}")

        if not self_overlap and (total_overlap == 0 or no_improvement_count >= max_no_improvement):
            print(f"Terminating at iteration {iteration+1}: no self-overlaps and overlap condition met")
            break

    return centers, radii, history

def plot_3d(self_points, sphere_centers, sphere_radii, cluster_centers=None, title="Negative Selection Algorithm in 3D Points"):
    # Plotting self-set points and spheres in 3D
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    # Plot self-set points
    ax.scatter(self_points[:,0], self_points[:,1], self_points[:,2], c='blue', s=10, alpha=0.5, label='Self-set points')
    # Plot cluster centers
    if cluster_centers is not None:
        ax.scatter(cluster_centers[:,0], cluster_centers[:,1], cluster_centers[:,2], c='black', s=80, marker='x', label='Cluster Centers')
    # Plot spheres
    for center, radius in zip(sphere_centers, sphere_radii):
        # Draw sphere surface (wireframe)
        u, v = np.mgrid[0:2*np.pi:12j, 0:np.pi:6j]
        x = center[0] + radius * np.cos(u) * np.sin(v)
        y = center[1] + radius * np.sin(u) * np.sin(v)
        z = center[2] + radius * np.cos(v)
        ax.plot_wireframe(x, y, z, color='red', alpha=0.3)
        # Draw sphere center
        ax.scatter(center[0], center[1], center[2], c='red', s=30)
    ax.set_title(title)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    plt.legend()
    plt.show()

def show_history(self_points, history, cluster_centers=None):
    # Show evolution of spheres over iterations
    for i, (centers, radii) in enumerate(history):
        plot_3d(self_points, centers, radii, cluster_centers, title=f"Negative Selection Algorithm Iteration {i+1}")

if __name__ == "__main__":
    # num_clusters = 70
    # points_per_cluster = 6
    # num_lymphocytes = 70
    # initial_radius = 1.0
    # max_iterations = 35
    # space_size = 5

    num_clusters = int(input("Enter the number of clusters(e.g. 70): "))
    points_per_cluster = int(input("Enter the number of points per cluster(e.g. 10): "))
    num_lymphocytes = int(input("Enter the number of lymphocytes(e.g. 115): "))
    initial_radius = float(input("Enter the initial radius for lymphocytes(e.g. 1.0): "))
    max_iterations = int(input("Enter the maximum number of iterations(e.g. 50): "))
    space_size = float(input("Enter the size of the 3D space (e.g. 15 for a 15x15x15): "))

    # Generating self data points
    self_points, cluster_centers = generate_self_set(num_clusters, points_per_cluster, cluster_spread=1.2, space_size=space_size)

    centers, radii, history = negative_selection(
        self_points,
        num_lymphocytes=num_lymphocytes,
        initial_radius=initial_radius,
        max_radius=6.0,
        min_radius=3.0,
        max_iterations=max_iterations,
        overlap_threshold=0.0,
        space_size=space_size
    )

    # Visualize evolution
    show_history(self_points, history, cluster_centers)

    # Visualize final result
    plot_3d(self_points, centers, radii, cluster_centers, title="Final Negative Selection Algorithm Spheres")