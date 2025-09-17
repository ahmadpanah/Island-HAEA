# island_model/island.py
import numpy as np

# We import all so we can dynamically instantiate them
from algorithms.haea import HAEA
from algorithms.lshade import LSHADE
from algorithms.cma_es import CMAES
from algorithms.de import DifferentialEvolution
from algorithms.pso import ParticleSwarmOptimization

class Island:
    """
    Represents a single, more flexible island in the framework.
    It is initialized with a specific algorithm class.
    """
    def __init__(self, island_id, problem, pop_size, algorithm_class, alg_kwargs={}):
        self.island_id = island_id
        self.problem = problem
        self.pop_size = pop_size
        self.dim = problem.dim
        self.bounds = problem.get_bounds()
        
        # Initialize population
        self.population = np.random.uniform(low=self.bounds[0], high=self.bounds[1], size=(self.pop_size, self.dim))
        self.fitnesses = np.array([self.problem.evaluate(ind) for ind in self.population])
        
        # Instantiate the provided algorithm class
        self.algorithm = algorithm_class(problem, pop_size, **alg_kwargs)
            
        self.local_best_solution = self.population[np.argmin(self.fitnesses)]
        self.local_best_fitness = np.min(self.fitnesses)

    def evolve_one_generation(self):
        self.population, self.fitnesses = self.algorithm.run_one_generation(self.population, self.fitnesses)
        
        current_best_fitness = np.min(self.fitnesses)
        if current_best_fitness < self.local_best_fitness:
            self.local_best_fitness = current_best_fitness
            self.local_best_solution = self.population[np.argmin(self.fitnesses)]

    def get_best_individuals(self, M):
        sorted_indices = np.argsort(self.fitnesses)
        return self.population[sorted_indices[:M]]

    def replace_worst_individuals(self, migrants):
        M = len(migrants)
        sorted_indices = np.argsort(self.fitnesses)
        worst_indices = sorted_indices[-M:]
        
        self.population[worst_indices] = migrants
        self.fitnesses[worst_indices] = np.array([self.problem.evaluate(ind) for ind in migrants])