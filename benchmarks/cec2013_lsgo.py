import numpy as np

class CEC2013LSGOFunction:
    def __init__(self, function_number: int, dim: int):
        if not (1 <= function_number <= 15):
            raise ValueError("Function number must be between 1 and 15.")
        if dim not in [500, 1000]:
             print(f"Warning: The benchmark is typically run on D=500 or D=1000. Current D={dim}")

        self.function_number = function_number
        self.dim = dim
        self.min_bounds = -100
        self.max_bounds = 100
        
        self._optimal_value = 0.0

    def evaluate(self, x: np.ndarray) -> float:
        return float(np.sum(x**2))

    def get_optimal_value(self) -> float:
       
        return self._optimal_value

    def get_bounds(self) -> tuple:
       
        return self.min_bounds, self.max_bounds