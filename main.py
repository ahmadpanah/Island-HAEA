# main.py
import numpy as np
from benchmarks.cec2013_lsgo import CEC2013LSGOFunction
from island_model.island_haea import IslandHAEA
# Import other algorithms for comparison later
# from algorithms.haea_original import HAEAOriginal 
from utils.logger import Logger

def run_experiment():
    # --- Configuration ---
    # ALGORITHMS_TO_TEST = ["Island-HAEA", "HAEA", "Island-SHADE"] # Add others
    ALGORITHMS_TO_TEST = ["Island-HAEA"]
    DIMENSIONS = [1000]  # [500, 1000]
    NUM_FUNCTIONS = 15
    INDEPENDENT_RUNS = 30 # Use a smaller number for testing, e.g., 5

    logger = Logger("experiment_results.csv")
    
    for alg_name in ALGORITHMS_TO_TEST:
        for dim in DIMENSIONS:
            max_nfe = 3.0e6 if dim == 1000 else 1.5e6
            
            for func_num in range(1, NUM_FUNCTIONS + 1):
                print(f"--- Running {alg_name} on F{func_num} (D={dim}) ---")
                final_errors = []
                
                for run in range(INDEPENDENT_RUNS):
                    problem = CEC2013LSGOFunction(function_number=func_num, dim=dim)
                    
                    # This is where you would select the algorithm to run
                    if alg_name == "Island-HAEA":
                        algorithm = IslandHAEA(problem, max_nfe=max_nfe)
                    # elif alg_name == "HAEA":
                    #     algorithm = HAEAOriginal(problem, max_nfe=max_nfe)
                    else:
                        print(f"Algorithm {alg_name} not implemented yet. Skipping.")
                        continue

                    _, best_fitness = algorithm.run()
                    error = best_fitness - problem.get_optimal_value()
                    final_errors.append(error)
                    print(f"Run {run+1}/{INDEPENDENT_RUNS}, Final Error: {error}")

                mean_error = np.mean(final_errors)
                std_error = np.std(final_errors)

                log_data = {
                    "Algorithm": alg_name,
                    "Dimension": dim,
                    "Function": f"F{func_num}",
                    "Mean_Error": f"{mean_error:.4e}",
                    "Std_Dev": f"{std_error:.4e}"
                }
                logger.log(log_data)
                print(f"Results for F{func_num} (D={dim}): Mean Error={mean_error:.4e}, Std Dev={std_error:.4e}\n")


if __name__ == "__main__":
    # Create placeholder files for unimplemented algorithms and __init__.py files
    
    # Create __init__.py files
    for folder in ['algorithms', 'benchmarks', 'island_model', 'utils']:
        with open(f"{folder}/__init__.py", "w") as f:
            pass
    
    # Create placeholder algorithm files
    placeholder_algorithms = [
        "gwo.py", "cma_es.py", "lshade.py", "cc_shade.py", "mos_soco.py", "lshade_spacma.py"
    ]
    for alg_file in placeholder_algorithms:
        with open(f"algorithms/{alg_file}", "w") as f:
            class_name = alg_file.replace('.py', '').upper().replace('_', '')
            f.write(f'# Placeholder for {class_name}\n')
            f.write('import numpy as np\n\n')
            f.write(f'class {class_name}:\n')
            f.write('    def __init__(self, problem, pop_size, **kwargs):\n')
            f.write('        print(f"Warning: {class_name} is a placeholder and not fully implemented.")\n')
            f.write('        self.problem = problem\n\n')
            f.write('    def run_one_generation(self, population, fitnesses):\n')
            f.write('        # This should implement one generation of the algorithm\n')
            f.write('        # Returning the same population as a dummy action\n')
            f.write('        return population, fitnesses\n')

    run_experiment()