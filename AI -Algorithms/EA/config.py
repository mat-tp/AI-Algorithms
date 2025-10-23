grid = {
    "size": 15,  # n x n grid, n >= 6
    "obstacles": [(0,0), (1,1), (2,2), (3,1), (0,4), (5,6)]
}

num_islands = 100

evolution = {
    "population_size": 70,
    "generations": 10000,
    "mutation_rate": 0.1,  
    "mutation_rates": [0.1] * num_islands,
    "migration_prob": 0.8,
    "migration_interval": 10,
    "islands": num_islands,
    "topology": "fully_connected"  # Ring/fully_connected topology
}

triomino_shapes = {

    # I-Triominoes
    "I_horizontal": [(0, 0), (0, 1), (0, 2)],
    "I_vertical": [(0, 0), (1, 0), (2, 0)],

    # L-Triominoes (1,1)
    "L_1_down_right": [(0, 0), (1, 0), (1, 1)],
    "L_1_down_left": [(0, 0), (1, 0), (1, -1)],
    "L_1_up_right": [(0, 0), (-1, 0), (-1, 1)],
    "L_1_up_left": [(0, 0), (-1, 0), (-1, -1)],
    "L_1_right_down": [(0, 0), (0, 1), (1, 1)],
    "L_1_right_up": [(0, 0), (0, 1), (-1, 1)],
    "L_1_left_down": [(0, 0), (0, -1), (1, -1)],
    "L_1_left_up": [(0, 0), (0, -1), (-1, -1)],

     # L-Triominoes (2,1)
    "L_2_down_right": [(0, 0), (1, 0), (2, 0), (2, 1)],
    "L_2_down_left": [(0, 0), (1, 0), (2, 0), (2, -1)],
    "L_2_up_right": [(0, 0), (-1, 0), (-2, 0), (-2, 1)],
    "L_2_up_left": [(0, 0), (-1, 0), (-2, 0), (-2, -1)],
    "L_2_right_down": [(0, 0), (0, 1), (0, 2), (1, 2)],
    "L_2_right_up": [(0, 0), (0, 1), (0, 2), (-1, 2)],
    "L_2_left_down": [(0, 0), (0, -1), (0, -2), (1, -2)],
    "L_2_left_up": [(0, 0), (0, -1), (0, -2), (-1, -2)],

    # L-Triominoes (3,1)
    "L_3_down_right": [(0, 0), (1, 0), (2, 0), (3, 0), (3, 1)],
    "L_3_down_left": [(0, 0), (1, 0), (2, 0), (3, 0), (3, -1)],
    "L_3_up_right": [(0, 0), (-1, 0), (-2, 0), (-3, 0), (-3, 1)],
    "L_3_up_left": [(0, 0), (-1, 0), (-2, 0), (-3, 0), (-3, -1)],
    "L_3_right_down": [(0, 0), (0, 1), (0, 2), (0, 3), (1, 3)],
    "L_3_right_up": [(0, 0), (0, 1), (0, 2), (0, 3), (-1, 3)],
    "L_3_left_down": [(0, 0), (0, -1), (0, -2), (0, -3), (1, -3)],
    "L_3_left_up": [(0, 0), (0, -1), (0, -2), (0, -3), (-1, -3)],
}
