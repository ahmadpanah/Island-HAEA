import numpy as np
from .island import Island

class IslandHAEA:
    """
    The main framework for Island-HAEA.
    Manages the archipelago of islands and the migration policy.
    """
    def __init__(self, problem, total_pop_size=500, num_islands=10, 
                 epoch_length=75, migration_size=2, max_nfe=3e6):
        
        self.problem = problem
        self.num_islands = num_islands
        self.pop_size_per_island = total_pop_size // num_islands
        self.epoch_length = epoch_length
        self.migration_size = migration_size
        self.max_nfe = max_nfe
        self.nfe = 0
        
        # As per the paper: 5 HAEA, 3 Exploitation (L-SHADE), 2 Exploration (CMA-ES)
        island_configs = ["HAEA"] * 5 + ["Exploitation"] * 3 + ["Exploration"] * 2
        
        self.islands = [
            Island(i, problem, self.pop_size_per_island, island_type=island_configs[i])
            for i in range(self.num_islands)
        ]
        self.nfe += total_pop_size # Initial evaluation
        
        self.global_best_fitness = np.inf
        self.global_best_solution = None
        self.update_global_best()

    def update_global_best(self):
        for island in self.islands:
            if island.local_best_fitness < self.global_best_fitness:
                self.global_best_fitness = island.local_best_fitness
                self.global_best_solution = island.local_best_solution

    def run(self):
        """Main optimization loop."""
        while self.nfe < self.max_nfe:
            # 1. Parallel Evolution within an Epoch
            for _ in range(self.epoch_length):
                if self.nfe >= self.max_nfe:
                    break
                
                # In a real implementation, this loop would be parallelized
                for island in self.islands:
                    island.evolve_one_generation()
                
                self.nfe += sum(island.pop_size for island in self.islands)
                self.update_global_best()

            # 2. Migration (Unidirectional Ring Topology)
            migrants_pool = [island.get_best_individuals(self.migration_size) for island in self.islands]
            
            for i in range(self.num_islands):
                source_island_idx = i
                target_island_idx = (i + 1) % self.num_islands
                
                migrants = migrants_pool[source_island_idx]
                self.islands[target_island_idx].replace_worst_individuals(migrants)
            
            print(f"NFE: {self.nfe}/{self.max_nfe}, Best Fitness: {self.global_best_fitness}")
        
        return self.global_best_solution, self.global_best_fitness