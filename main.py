import numpy as np
from benchmarks.cec2013_lsgo import CEC2013LSGOFunction
from island_model.island_haea import IslandHAEA
from algorithms.haea_original import HAEAOriginal
from algorithms.island_shade import IslandSHADE
from utils.logger import Logger

def run_experiment():
    # --- Configuration ---
    ALGORITHMS_TO_TEST = ["Island-HAEA", "HAEA", "Island-SHADE"] # Add others as they are implemented
    DIMENSIONS = [1000]  # Use a single dimension for faster testing first
    NUM_FUNCTIONS = 15
    INDEPENDENT_RUNS = 5 # Use a smaller number for testing, then set to 30

    logger = Logger("experiment_results.csv")
    
    for alg_name in ALGORITHMS_TO_TEST:
        for dim in DIMENSIONS:
            max_nfe = 3.0e6 if dim == 1000 else 1.5e6
            
            for func_num in range(1, NUM_FUNCTIONS + 1):
                print(f"--- Running {alg_name} on F{func_num} (D={dim}) ---")
                final_errors = []
                
                for run in range(INDEPENDENT_RUNS):
                    problem = CEC2013LSGOFunction(function_number=func_num, dim=dim)
                    
                    algorithm = None
                    if alg_name == "Island-HAEA":
                        algorithm = IslandHAEA(problem, max_nfe=max_nfe)
                    elif alg_name == "HAEA":
                        algorithm = HAEAOriginal(problem, max_nfe=max_nfe)
                    elif alg_name == "Island-SHADE":
                        algorithm = IslandSHADE(problem, max_nfe=max_nfe)
                    else:
                        print(f"Algorithm {alg_name} not implemented yet. Skipping.")
                        continue

                    _, best_fitness = algorithm.run()
                    error = best_fitness - problem.get_optimal_value()
                    final_errors.append(error)
                    print(f"Run {run+1}/{INDEPENDENT_RUNS}, Final Error: {error:.4e}")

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
                print(f"Results for {alg_name} on F{func_num} (D={dim}): Mean Error={mean_error:.4e}, Std Dev={std_error:.4e}\n")

if __name__ == "__main__":
    run_experiment()