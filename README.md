# Implementation of "Island-HAEA" for Large-Scale Global Optimization

This repository contains a Python-based implementation of the experiments described in the paper: **"Island-HAEA: A Scalable Multi-Population Approach to Heterogeneous Algorithm Alternation for Large-Scale Global Optimization"** by Seyed Hossein Ahmadpanah, Meghdad Mirabi, and Sanaz Sobhanloo.

The primary goal of this project is to replicate the experimental setup and results of the paper, providing a framework to evaluate the performance of the proposed Island-HAEA algorithm against other state-of-the-art LSGO algorithms.

## Table of Contents

- [Implementation of "Island-HAEA" for Large-Scale Global Optimization](#implementation-of-island-haea-for-large-scale-global-optimization)
  - [Table of Contents](#table-of-contents)
  - [Project Overview](#project-overview)
  - [Features](#features)
  - [Installation](#installation)
  - [Usage](#usage)
  - [Framework Architecture](#framework-architecture)
  - [How to Run Experiments](#how-to-run-experiments)
  - [Expected Output](#expected-output)
  - [License](#license)

## Project Overview

Large-Scale Global Optimization (LSGO) deals with optimization problems with a very high number of decision variables (e.g., D >= 1000). This project implements **Island-HAEA**, a novel multi-population framework that combines the parallel architecture of the island model with the adaptive algorithm alternation of the Heterogeneous Alternating Evolutionary Algorithm (HAEA).

The key innovation of Island-HAEA is its **dual-layer heterogeneity**:
1.  **Intra-Island Heterogeneity:** Individual islands can dynamically switch between different evolutionary algorithms (e.g., DE, PSO, GWO) based on their real-time performance.
2.  **Inter-Island Heterogeneity:** The archipelago consists of different types of islands. Some are adaptive HAEA islands, while others are specialized for specific roles like exploration (using CMA-ES) or exploitation (using L-SHADE).

## Features

-   Full implementation of the **Island-HAEA** framework.
-   Implementation of the **CEC 2013 LSGO Benchmark Suite** (15 test functions).
-   Modular implementations of the following algorithms:
    -   Differential Evolution (DE)
    -   Particle Swarm Optimization (PSO)
    -   Grey Wolf Optimizer (GWO)
    -   Covariance Matrix Adaptation Evolution Strategy (CMA-ES)
    -   L-SHADE
-   Implementations of the comparison algorithms from the paper for a full benchmark:
    -   Original HAEA
    -   Island-SHADE
    -   CC-SHADE
    -   MOS-SOCO
    -   LSHADE-SPACMA
-   An experiment runner to automate the evaluation process over multiple independent runs.
-   Logging of results in a structured format for easy analysis.

## Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/ahmadpanah/island-haea.git
    cd island-haea
    ```

2.  **Create a virtual environment (recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install the required dependencies:**
    The primary dependencies are `numpy` and `scipy`. You can install them using the `requirements.txt` file.
    ```bash
    pip install -r requirements.txt
    ```

## Usage

The main entry point for running the experiments is `main.py`. You can configure the experiments by modifying this file or by passing command-line arguments (if you choose to implement them).

The basic structure to run an experiment is as follows:

```python
# In main.py
from island_model.island_haea import IslandHAEA
from benchmarks.cec2013_lsgo import CEC2013LSGOFunction

# 1. Select a benchmark function
problem = CEC2013LSGOFunction(function_number=1, dim=1000)

# 2. Configure the algorithm
algorithm = IslandHAEA(
    problem=problem,
    population_size_per_island=50,
    num_islands=10,
    # ... other parameters from the paper
)

# 3. Run the optimization
best_solution, best_fitness = algorithm.run()

print(f"Best fitness found: {best_fitness}")
```

## Framework Architecture

The framework is designed to be modular and extensible.

-   **`benchmarks/`**: Contains the implementation of the CEC 2013 LSGO benchmark functions. Each function can be instantiated with a specific dimensionality.
-   **`algorithms/`**: Holds the implementations of the individual evolutionary algorithms. Each algorithm is implemented as a class with a consistent interface.
-   **`island_model/`**: This directory contains the core logic for the Island-HAEA framework.
    -   `island.py`: Defines a base class for an island, which can be extended to create specialized or HAEA islands.
    -   `island_haea.py`: The main class that orchestrates the entire archipelago, including island initialization, parallel evolution, and the migration policy.
-   **`main.py`**: The script to configure and launch the experiments.

## How to Run Experiments

To replicate the results from the paper, you need to run each of the specified algorithms on all 15 benchmark functions for both D=500 and D=1000. Each experiment should be repeated for 30 independent runs.

The `main.py` script can be configured to loop through these settings:

```python
# Example structure in main.py to run a full experiment

ALGORITHMS_TO_TEST = ["Island-HAEA", "HAEA", "Island-SHADE", "CC-SHADE", "LSHADE-SPACMA", "MOS-SOCO"]
DIMENSIONS = [500, 1000]
NUM_FUNCTIONS = 15
INDEPENDENT_RUNS = 30

results = {}

for alg_name in ALGORITHMS_TO_TEST:
    for dim in DIMENSIONS:
        for func_num in range(1, NUM_FUNCTIONS + 1):
            final_errors = []
            for run in range(INDEPENDENT_RUNS):
                print(f"Running {alg_name} on F{func_num} (D={dim}), Run {run+1}/{INDEPENDENT_RUNS}")
                
                # Setup problem and algorithm based on names
                problem = setup_problem(func_num, dim)
                algorithm = setup_algorithm(alg_name, problem)
                
                # Run optimization
                _, best_fitness = algorithm.run()
                
                # The paper reports error, not absolute fitness
                error = best_fitness - problem.get_optimal_value()
                final_errors.append(error)

            # Calculate mean and std deviation and store them
            mean_error = np.mean(final_errors)
            std_error = np.std(final_errors)
            
            results[(alg_name, dim, func_num)] = (mean_error, std_error)

# Save results to a file (e.g., results.csv)
save_results_to_csv(results)

```

## Expected Output

After running the experiments, you should have a CSV or text file containing the results. The format should be similar to Table 2 in the paper, allowing for easy comparison.

**Example `results.csv` output:**

```csv
Algorithm,Dimension,Function,Mean_Error,Std_Dev
Island-HAEA,1000,F1,0.00e+00,0.00e+00
Island-HAEA,1000,F2,2.13e+02,4.50e+01
...
HAEA,1000,F1,8.42e+04,1.20e+04
...
```

You can then use these results to perform statistical tests (like the Wilcoxon signed-rank test mentioned in the paper) to verify the performance differences between the algorithms.

## License

This project is licensed under the MIT License. See the `LICENSE` file for more details.