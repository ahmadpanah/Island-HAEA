import numpy as np
from algorithms.haea import HAEA
from algorithms.lshade import LSHADE # Placeholder
from algorithms.cma_es import CMAES # Placeholder

class Island:

    def __init__(self, island_id, problem, pop_size, island_type="HAEA"):
        self.island_id = island_id
        self.problem = problem
        self.pop_size = pop_size
        self.dim = problem.dim
        self.bounds = problem.get_bounds()
        self.island_type = island_type
        
        # Initialize population
        self.population = np.random.uniform(low=self.bounds[0], high=self.bounds[1], size=(self.pop_size, self.dim))
        self.fitnesses = np.array([self.problem.evaluate(ind) for ind in self.population])
        
        # Choose the evolutionary algorithm for this island
        if self.island_type == "HAEA":
            self.algorithm = HAEA(problem, pop_size)
        elif self.island_type == "Exploitation":
            # L-SHADE is a good choice for exploitation
            self.algorithm = LSHADE(problem, pop_size)
        elif self.island_type == "Exploration":
            # CMA-ES is good for exploration
            self.algorithm = CMAES(problem, pop_size)
        else:
            raise ValueError(f"Unknown island type: {self.island_type}")
            
        self.local_best_solution = self.population[np.argmin(self.fitnesses)]
        self.local_best_fitness = np.min(self.fitnesses)

    def evolve_one_generation(self):
        """Run one generation of the island's assigned algorithm."""
        self.population, self.fitnesses = self.algorithm.run_one_generation(self.population, self.fitnesses)
        
        # Update local best
        current_best_fitness = np.min(self.fitnesses)
        if current_best_fitness < self.local_best_fitness:
            self.local_best_fitness = current_best_fitness
            self.local_best_solution = self.population[np.argmin(self.fitnesses)]

    def get_best_individuals(self, M):
        """Returns the top M individuals from the island."""
        sorted_indices = np.argsort(self.fitnesses)
        return self.population[sorted_indices[:M]]

    def replace_worst_individuals(self, migrants):
        """Replaces the worst M individuals with migrants."""
        M = len(migrants)
        sorted_indices = np.argsort(self.fitnesses)
        worst_indices = sorted_indices[-M:]
        
        self.population[worst_indices] = migrants
        # Re-evaluate fitness for the new individuals
        self.fitnesses[worst_indices] = np.array([self.problem.evaluate(ind) for ind in migrants])