import numpy as np
import cma

class CMAES:
    """
    A wrapper for the CMA-ES algorithm from the 'cma' library to fit the
    project's 'run_one_generation' structure.
    """
    def __init__(self, problem, pop_size, **kwargs):
        self.problem = problem
        self.pop_size = pop_size
        self.dim = problem.dim
        self.bounds = problem.get_bounds()
        
        # Initial guess for the mean (center of the search space)
        x0 = np.random.uniform(low=self.bounds[0], high=self.bounds[1], size=self.dim)
        
        # Initial standard deviation (a fraction of the search space width)
        sigma0 = (self.bounds[1] - self.bounds[0]) / 4  
        
        cma_options = {'popsize': self.pop_size, 'bounds': [self.bounds[0], self.bounds[1]]}
        self.es = cma.CMAEvolutionStrategy(x0, sigma0, cma_options)
        
        # Flag to indicate if the algorithm has provided its first population
        self.is_initialized = False

    def run_one_generation(self, population, fitnesses):
        """
        For CMA-ES, we ignore the incoming population and use the internal state,
        as CMA-ES is not a traditional population-based algorithm in the same way.
        """
        # Ask for a new set of solutions
        new_population = self.es.ask()
        
        # Evaluate the new solutions
        new_fitnesses = [self.problem.evaluate(ind) for ind in new_population]
        
        # Tell the results back to the optimizer
        self.es.tell(new_population, new_fitnesses)
        
        return np.array(new_population), np.array(new_fitnesses)