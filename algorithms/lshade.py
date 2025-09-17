
import numpy as np

class LSHADE:

    def __init__(self, problem, pop_size, **kwargs):
        self.problem = problem
        self.initial_pop_size = pop_size
        self.pop_size = pop_size
        self.dim = problem.dim
        self.bounds = problem.get_bounds()
        
        # L-SHADE parameters
        self.archive_size = int(pop_size * 2) # A common setting
        self.archive = []
        self.memory_size = 6
        self.memory_F = np.full(self.memory_size, 0.5)
        self.memory_CR = np.full(self.memory_size, 0.5)
        self.memory_idx = 0

    def run_one_generation(self, population, fitnesses):
        new_population = np.copy(population)
        new_fitnesses = np.copy(fitnesses)
        
        successful_F = []
        successful_CR = []

        for i in range(self.pop_size):
            # 1. Generate F and CR for the current individual
            mem_rand_idx = np.random.randint(self.memory_size)
            mu_F = self.memory_F[mem_rand_idx]
            mu_CR = self.memory_CR[mem_rand_idx]

            # Generate F
            F = -1
            while F <= 0:
                F = np.random.standard_cauchy() * 0.1 + mu_F
            F = min(F, 1.0)

            # Generate CR
            CR = np.random.normal(mu_CR, 0.1)
            CR = np.clip(CR, 0, 1)

            # 2. Mutation: current-to-pbest/1
            p = 0.11 # p-best value from the original paper
            p_best_count = max(2, int(self.pop_size * p))
            p_best_indices = np.argsort(fitnesses)[:p_best_count]
            p_best_idx = np.random.choice(p_best_indices)
            p_best_vec = population[p_best_idx]

            # Select r1 and r2
            all_indices = list(range(self.pop_size)) + list(range(len(self.archive)))
            all_indices.remove(i)
            r1, r2 = np.random.choice(all_indices, 2, replace=False)
            
            combined_pop = np.vstack([population, self.archive]) if self.archive else population
            
            mutant = population[i] + F * (p_best_vec - population[i]) + F * (combined_pop[r1] - combined_pop[r2])
            mutant = np.clip(mutant, self.bounds[0], self.bounds[1])

            # 3. Crossover
            cross_points = np.random.rand(self.dim) < CR
            j_rand = np.random.randint(0, self.dim)
            cross_points[j_rand] = True
            trial_vector = np.where(cross_points, mutant, population[i])

            # 4. Selection
            trial_fitness = self.problem.evaluate(trial_vector)
            if trial_fitness < fitnesses[i]:
                new_population[i] = trial_vector
                new_fitnesses[i] = trial_fitness
                
                # Add old solution to archive
                self.archive.append(population[i])
                if len(self.archive) > self.archive_size:
                    self.archive.pop(np.random.randint(len(self.archive)))
                
                # Store successful parameters
                successful_F.append(F)
                successful_CR.append(CR)

        # 5. Update Memory
        if successful_F:
            # Weighted Lehmer mean
            weights = np.array([abs(new_fitnesses[i] - fitnesses[i]) for i in range(self.pop_size)])
            weights_sum = np.sum(weights)
            weights = weights / weights_sum if weights_sum > 0 else np.ones_like(weights) / len(weights)
            
            mean_F = np.sum(np.array(successful_F)**2) / np.sum(successful_F)
            mean_CR = np.sum(np.array(successful_CR)**2) / np.sum(successful_CR)
            
            self.memory_F[self.memory_idx] = mean_F
            self.memory_CR[self.memory_idx] = mean_CR
            self.memory_idx = (self.memory_idx + 1) % self.memory_size

        return new_population, new_fitnesses