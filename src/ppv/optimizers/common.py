from dataclasses import dataclass
import numpy as np

@dataclass
class OptimizerResult:
    best_position: np.ndarray
    best_fitness: float
    history: list

def _get_attr(obj, names, default=None):
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
        if isinstance(obj, dict) and name in obj:
            return obj[name]
    return default

def run_pymetaheuristic(algorithm, objective, lower, upper, population_size, iterations, seed):
    import pymetaheuristic
    kwargs = {
        "algorithm": algorithm,
        "target_function": objective,
        "min_values": list(lower),
        "max_values": list(upper),
        "seed": seed,
        "store_history": False,
    }
    if hasattr(pymetaheuristic, "Termination"):
        kwargs["termination"] = pymetaheuristic.Termination(
            max_steps=iterations,
            max_evaluations=max(population_size * iterations, population_size),
        )
    else:
        kwargs["max_steps"] = iterations

    variants = [
        {"population_size": population_size},
        {"size": population_size},
        {"swarm_size": population_size},
        {"n_agents": population_size},
        {},
    ]

    last_error = None
    for extra in variants:
        try:
            result = pymetaheuristic.optimize(**kwargs, **extra)
            pos = _get_attr(result, ["best_position", "position", "best_solution"])
            fit = _get_attr(result, ["best_fitness", "fitness", "best_value"])
            if pos is None:
                raise RuntimeError("best_position not returned")
            if fit is None:
                fit = objective(pos)
            return OptimizerResult(
                best_position=np.asarray(pos, dtype=float),
                best_fitness=float(fit),
                history=[],
            )
        except TypeError as exc:
            last_error = exc
            continue
    raise last_error
