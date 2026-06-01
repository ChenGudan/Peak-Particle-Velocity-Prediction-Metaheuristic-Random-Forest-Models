from .common import run_pymetaheuristic

def optimize(objective, lower, upper, population_size=40, iterations=300, seed=2026):
    return run_pymetaheuristic("lso_spectrum", objective, lower, upper, population_size, iterations, seed)
