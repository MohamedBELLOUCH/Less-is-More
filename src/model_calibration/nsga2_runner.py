"""pymoo NSGA-II with the same threshold dictionary interface as the BO runners."""
import numpy as np
from scipy.stats import qmc
from tqdm.auto import tqdm

from .morbo_runner import _positive_integer
from .threshold_space import ThresholdSpace, pareto_mask_minimize, hypervolume_2d_minimize


def run_nsga2(objective, horizons, *, steps=20, n_initial=16, batch_size=1,
              reference_point, seed=42, progress=True):
    """Use a Sobol population and one offspring per step by default.

    The external nondominated archive includes all evaluated candidates, matching
    the reporting convention of MORBO and qNParEGO. Initialization is step zero.
    """
    try:
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.core.problem import ElementwiseProblem
        from pymoo.core.callback import Callback
        from pymoo.operators.crossover.sbx import SBX
        from pymoo.operators.mutation.pm import PM
        from pymoo.optimize import minimize
    except ImportError as error:
        raise ImportError('NSGA-II requires pymoo; install the project optimization extra in this kernel.') from error
    space = ThresholdSpace(horizons)
    steps = _positive_integer(steps, 'steps')
    n_initial = _positive_integer(n_initial, 'n_initial', 2)
    batch_size = _positive_integer(batch_size, 'batch_size')
    seed = _positive_integer(seed, 'seed', 0)
    reference = np.asarray(reference_point, float)
    if reference.shape != (2,) or not np.isfinite(reference).all():
        raise ValueError('Supply one finite reference point for all algorithms')
    X, Y, history = [], [], []

    class Objective(ElementwiseProblem):
        def __init__(self):
            super().__init__(n_var=space.dimension, n_obj=2, xl=0., xu=1.)

        def _evaluate(self, x, out, *args, **kwargs):
            value = np.asarray(objective(space.unflatten(x)), float)
            if value.shape != (2,) or not np.isfinite(value).all():
                raise ValueError('NSGA-II requires two finite minimization objectives')
            X.append(np.asarray(x).copy())
            Y.append(value.copy())
            out['F'] = value

    with tqdm(total=steps, desc='NSGA-II', unit='step', disable=not progress) as bar:
        class Record(Callback):
            def notify(self, algorithm):
                step = len(history)
                history.append(dict(step=step, n_evaluations=len(Y),
                    hypervolume=hypervolume_2d_minimize(Y, reference)))
                if step:
                    bar.update(1)

        initial = qmc.Sobol(d=space.dimension, scramble=True, seed=seed).random_base2(
            (n_initial - 1).bit_length())[:n_initial]
        algorithm = NSGA2(pop_size=n_initial, n_offsprings=batch_size, sampling=initial,
            crossover=SBX(prob=.9, eta=15), mutation=PM(eta=20), eliminate_duplicates=True)
        minimize(Objective(), algorithm, ('n_gen', steps + 1), seed=seed,
                 callback=Record(), verbose=False, copy_algorithm=False)
    if len(history) != steps + 1:
        raise RuntimeError('NSGA-II stopped before completing the requested steps')
    X, Y = np.asarray(X), np.asarray(Y)
    mask = pareto_mask_minimize(Y)
    return dict(X=X, Y=Y, pareto_X=X[mask], pareto_Y=Y[mask], history=history,
        pareto_threshold_sequences=[space.unflatten(row) for row in X[mask]],
        reference_point=reference, seed=seed, steps=steps, n_initial=n_initial,
        batch_size=batch_size, dimension=space.dimension, horizons=dict(space.horizons),
        class_order=space.class_keys, algorithm='NSGA-II (pymoo)',
        objective_convention='(overhead, negative learning performance), both minimized')
