# island_model/island_haea.py (Updated)
import numpy as np
from .island import Island
from algorithms.haea import HAEA
from algorithms.lshade import LSHADE
from algorithms.cma_es import CMAES

class IslandHAEA:
    def __init__(self, problem, total_pop_size=500, num_islands=10, 
                 epoch_length=75, migration_size=2, max_nfe=3e6):
        
        self.problem = problem
        self.num_islands = num_islands
        self.pop_size_per_island = total_pop_size // num_islands
        self.epoch_length = epoch_length
        self.migration_size = migration_size
        self.max_nfe = max_nfe
        self.nfe = 0
        
        # Define the algorithm classes for each role
        alg_map = {
            "HAEA": HAEA,
            "Exploitation": LSHADE,
            "Exploration": CMAES
        }
        
        # As per the paper: 5 HAEA, 3 Exploitation, 2 Exploration
        island_roles = ["HAEA"] * 5 + ["Exploitation"] * 3 + ["Exploration"] * 2
        
        self.islands = [
            Island(i, problem, self.pop_size_per_island, algorithm_class=alg_map[island_roles[i]])
            for i in range(self.num_islands)
        ]
        
        self.nfe += total_pop_size
        self.global_best_fitness = np.inf
        self.global_best_solution = None
        self.update_global_best()

    def update_global_best(self):
        # ... (rest of the file is the same as before) ...
        for island in self.islands:
            if island.local_best_fitness < self.global_best_fitness:
                self.global_best_fitness = island.local_best_fitness
                self.global_best_solution = island.local_best_solution

    def run(self):
        while self.nfe < self.max_nfe:
            for _ in range(self.epoch_length):
                if self.nfe >= self.max_nfe:
                    break
                for island in self.islands:
                    island.evolve_one_generation()
                self.nfe += sum(island.pop_size for island in self.islands)
                self.update_global_best()

            migrants_pool = [island.get_best_individuals(self.migration_size) for island in self.islands]
            for i in range(self.num_islands):
                source_island_idx = i
                target_island_idx = (i + 1) % self.num_islands
                self.islands[target_island_idx].replace_worst_individuals(migrants_pool[source_island_idx])
            
            print(f"NFE: {int(self.nfe)}/{int(self.max_nfe)}, Best Fitness: {self.global_best_fitness:.4e}", end='\r')
        print()
        return self.global_best_solution, self.global_best_fitness