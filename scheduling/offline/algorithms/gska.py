"""GSKA：求解器知识型算法（对比算法）"""

import time, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', '..', '..', '..', 'run', 'mealpy-3.0.1'))
from .base import BaseOfflineScheduler
sys.path.insert(0, os.path.normpath(os.path.join(
    os.path.dirname(__file__), '..', '..', '..', '..')))
from config import GSKA_PARAMS


class GSKAScheduler(BaseOfflineScheduler):
    def __init__(self, **kwargs):
        params = {**GSKA_PARAMS, **kwargs}
        super().__init__(name='GSKA', **params)

    def solve(self, problem) -> tuple:
        try:
            from mealpy.human_based.GSKA import DevGSKA
        except ImportError:
            mealpy_path = os.path.normpath(os.path.join(
                os.path.dirname(__file__), '..', '..', '..', '..', '..', '..', '..', 'run', 'mealpy-3.0.1'))
            sys.path.insert(0, mealpy_path)
            from mealpy.human_based.GSKA import DevGSKA

        params = {k: v for k, v in self.params.items()
                  if k in ('epoch', 'pop_size', 'pb', 'kr')}
        model = DevGSKA(**params)
        t0 = time.time()
        sol = model.solve(problem)
        runtime = time.time() - t0
        self._last_history = model.history.list_global_best_fit
        return sol.solution, sol.target.fitness, runtime
