import numpy as np
from .haea import HAEA

class HAEAOriginal:
    """
    The original single-population HAEA framework for comparison.
    """
    def __init__(self, problem, total_pop_size=500, max_nfe=3e6):
        self.problem = problem
        self.pop_size = total_pop_size
        self.max_nfe = max_nfe
        self.nfe = 0
        
        self.bounds = problem.get_bounds()
        self.dim = problem.dim
        
        # Initialize population
        self.population = np.random.uniform(low=self.bounds[0], high=self.bounds[1], size=(self.pop_size, self.dim))
        self.fitnesses = np.array([self.problem.evaluate(ind) for ind in self.population])
        self.nfe += self.pop_size
        
        self.haea_logic = HAEA(problem, self.pop_size)
        
        self.global_best_fitness = np.min(self.fitnesses)
        self.global_best_solution = self.population[np.argmin(self.fitnesses)]
        
    def run(self):
        while self.nfe < self.max_nfe:
            self.population, self.fitnesses = self.haea_logic.run_one_generation(self.population, self.fitnesses)
            self.nfe += self.pop_size # Assuming each generation costs 1 NFE per individual
            
            current_best_fitness = np.min(self.fitnesses)
            if current_best_fitness < self.global_best_fitness:
                self.global_best_fitness = current_best_fitness
                self.global_best_solution = self.population[np.argmin(self.fitnesses)]
            
            print(f"NFE: {int(self.nfe)}/{int(self.max_nfe)}, Best Fitness: {self.global_best_fitness:.4e}", end='\r')
        print()
        return self.global_best_solution, self.global_best_fitness