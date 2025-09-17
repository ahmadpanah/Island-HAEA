import numpy as np

class DifferentialEvolution:
    """
    Implements the DE/rand/1/bin variant of Differential Evolution.
    """
    def __init__(self, problem, pop_size, F=0.5, CR=0.9):
        self.problem = problem
        self.pop_size = pop_size
        self.F = F  # Mutation factor
        self.CR = CR  # Crossover rate
        self.dim = problem.dim
        self.bounds = problem.get_bounds()

    def run_one_generation(self, population, fitnesses):
        new_population = np.copy(population)
        new_fitnesses = np.copy(fitnesses)
        
        for i in range(self.pop_size):
            # 1. Mutation
            idxs = [idx for idx in range(self.pop_size) if idx != i]
            a, b, c = population[np.random.choice(idxs, 3, replace=False)]
            mutant_vector = a + self.F * (b - c)
            mutant_vector = np.clip(mutant_vector, self.bounds[0], self.bounds[1])

            # 2. Crossover
            cross_points = np.random.rand(self.dim) < self.CR
            j_rand = np.random.randint(0, self.dim)
            cross_points[j_rand] = True
            trial_vector = np.where(cross_points, mutant_vector, population[i])

            # 3. Selection
            trial_fitness = self.problem.evaluate(trial_vector)
            if trial_fitness < fitnesses[i]:
                new_population[i] = trial_vector
                new_fitnesses[i] = trial_fitness
        
        return new_population, new_fitnesses