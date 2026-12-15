import numpy as np
from collections.abc import Callable

def propagate(
    rng: np.random.Generator,
    inputs: list[tuple],
    func: Callable,
    n_samples: int
) -> np.ndarray:
    """
    Description:
    ----------
    Propagate uncertain inputs through a function using Monte Carlo sampling.

    Args:    
    ----------
    rng : np.random.Generator
        Random number generator used to draw samples.
    inputs : list of tuples
        Describes each input and its probability distribution.
        Supported types are constant, normal, poisson, empirical and uniform.
    func : Callable
        Function that takes the sampled inputs as arguments.
    n_samples : int
        Number of Monte Carlo samples to generate.

    Returns:
    ----------
    np.ndarray
        The propagated values of func for all generated samples.

        
    Raises:
    ----------
    ValueError - If an unknown distribution is given

    Example:
    ----------
    >>> rng = np.random.default_rng(seed=42)
    >>> inputs = [("normal", 0, 1), ("poisson", 5)]
    >>> def my_func(x, y):
    >>>     return x + y
    >>> results = propagate(rng, inputs, my_func, n_samples=1000)
    >>> returns an array of 1000 samples of the sum of a normal and a poisson random variable.
    """

    # Store the random samples for each input here
    samples = []

    # Generate samples for each specified input
    for input_spec in inputs:

        distribution = input_spec[0]

        if distribution == "constant":
            value = input_spec[1]
            sample = np.full(n_samples, value)

        elif distribution == "normal":
            mean = input_spec[1]
            sigma = input_spec[2]
            sample = rng.normal(mean, sigma, n_samples)

        elif distribution == "poisson":
            lam = input_spec[1]
            sample = rng.poisson(lam, n_samples)

        elif distribution == "empirical":
            observations = input_spec[1]
            sample = rng.choice(observations, n_samples)
        
        elif distribution == "bootstrap":
            observations = input_spec[1]
            samples = rng.choice(observations, n_samples, replace=True)
        
        elif distribution == "uniform":
            low = input_spec[1]
            high = input_spec[2]
            sample = rng.uniform(low, high, n_samples)

        else:
            raise ValueError(f"Unknown distribution: {distribution}")

        samples.append(sample)

    # Pass all sampled inputs to the function
    results = func(*samples)

    return np.asarray(results)
