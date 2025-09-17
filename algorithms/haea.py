import numpy as np
from .de import DifferentialEvolution
from .pso import ParticleSwarmOptimization

class HAEA:
    """
    Heterogeneous Alternating Evolutionary Algorithm for a single population.
    Dynamically selects a sub-algorithm to run based on performance.
    """
    def __init__(self, problem, pop_size):
        self.problem = problem
        self.pop_size = pop_size
        
        # 1. Initialize sub-algorithms
        self.sub_algorithms = {
            "DE": DifferentialEvolution(problem, pop_size),
            "PSO": ParticleSwarmOptimization(problem, pop_size),
            # "GWO": GreyWolfOptimizer(problem, pop_size)
        }
        self.alg_names = list(self.sub_algorithms.keys())
        self.num_algs = len(self.alg_names)
        
        # 2. Initialize weights for algorithm selection (equal at the start)
        self.weights = np.ones(self.num_algs)

    def run_one_generation(self, population, fitnesses):
        # 1. Select an algorithm based on weights (roulette wheel selection)
        probabilities = self.weights / np.sum(self.weights)
        selected_alg_name = np.random.choice(self.alg_names, p=probabilities)
        selected_alg = self.sub_algorithms[selected_alg_name]
        
        # Store fitness before running the algorithm to measure improvement
        fitness_before = np.sum(fitnesses)
        
        # 2. Run one generation of the selected algorithm
        new_population, new_fitnesses = selected_alg.run_one_generation(population, fitnesses)
        
        # 3. Update weights based on performance improvement
        fitness_after = np.sum(new_fitnesses)
        improvement = max(0, fitness_before - fitness_after)
        
        # Simple weight update rule: add improvement to the weight of the selected algorithm
        alg_index = self.alg_names.index(selected_alg_name)
        self.weights[alg_index] += improvement
        
        # Normalize weights to prevent them from growing indefinitely
        if np.sum(self.weights) > 1000: # Some threshold
             self.weights /= np.sum(self.weights)

        return new_population, new_fitnesses