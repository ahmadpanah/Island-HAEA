import numpy as np

class ParticleSwarmOptimization:
    """
    Implements a standard Particle Swarm Optimization (PSO) algorithm.
    """
    def __init__(self, problem, pop_size, w=0.5, c1=1.5, c2=1.5):
        self.problem = problem
        self.pop_size = pop_size
        self.dim = problem.dim
        self.bounds = problem.get_bounds()
        
        self.w = w    # Inertia weight
        self.c1 = c1  # Cognitive coefficient
        self.c2 = c2  # Social coefficient

        # Initialize velocities, personal bests, and global best
        self.velocities = np.zeros((self.pop_size, self.dim))
        self.pbest_positions = None
        self.pbest_fitnesses = np.full(self.pop_size, np.inf)
        self.gbest_position = None
        self.gbest_fitness = np.inf

    def run_one_generation(self, population, fitnesses):
        # Initialize personal and global bests on the first run
        if self.pbest_positions is None:
            self.pbest_positions = np.copy(population)
            self.pbest_fitnesses = np.copy(fitnesses)
            gbest_idx = np.argmin(fitnesses)
            self.gbest_position = population[gbest_idx]
            self.gbest_fitness = fitnesses[gbest_idx]

        # Update pbest and gbest
        for i in range(self.pop_size):
            if fitnesses[i] < self.pbest_fitnesses[i]:
                self.pbest_positions[i] = population[i]
                self.pbest_fitnesses[i] = fitnesses[i]
            if fitnesses[i] < self.gbest_fitness:
                self.gbest_position = population[i]
                self.gbest_fitness = fitnesses[i]

        # Update velocities and positions
        for i in range(self.pop_size):
            r1 = np.random.rand(self.dim)
            r2 = np.random.rand(self.dim)
            
            cognitive_velocity = self.c1 * r1 * (self.pbest_positions[i] - population[i])
            social_velocity = self.c2 * r2 * (self.gbest_position - population[i])
            
            self.velocities[i] = self.w * self.velocities[i] + cognitive_velocity + social_velocity
            population[i] = population[i] + self.velocities[i]
            population[i] = np.clip(population[i], self.bounds[0], self.bounds[1])

        # Re-evaluate fitnesses after moving
        new_fitnesses = np.array([self.problem.evaluate(ind) for ind in population])
        
        return population, new_fitnesses