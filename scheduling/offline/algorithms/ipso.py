"""
IPSO：改进粒子群优化算法（论文提出算法）

与标准PSO的改进点（论文第三章）：
  1. 自适应粒子初始化：按各业务流周期边界初始化位置，并设置速度边界
  2. 动态惯性权重：采用余弦递减策略，平衡全局探索与局部搜索
  3. 综合学习策略：社会学习目标在全局最优与随机粒子历史最优之间切换

依赖：本地mealpy库中的ImprovedPSO。该类已实现上述三项机制。
"""

import time
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', '..', '..', '..', 'run', 'mealpy-3.0.1'))
from .base import BaseOfflineScheduler
import sys as _sys
_CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            '..', '..', '..', '..')
_sys.path.insert(0, _CONFIG_DIR)
from config import IPSO_PARAMS


class IPSOScheduler(BaseOfflineScheduler):
    """
    IPSO（改进PSO）调度算法封装。
    参数：epoch, pop_size, c1, c2, w_min, w_max, eta。
    """

    def __init__(self, **kwargs):
        params = {**IPSO_PARAMS, **kwargs}
        super().__init__(name='IPSO', **params)

    def solve(self, problem) -> tuple:
        """
        调用改进 PSO 求解发送偏移量优化问题。

        problem 的每个维度对应一条业务流在自身周期内的发送偏移量。返回值保持
        离线算法统一接口：最优解向量、目标函数值和实际搜索耗时。
        """

        try:
            from mealpy.swarm_based.PSO import ImprovedPSO
        except ImportError:
            # 路径降级：尝试从相对位置导入
            mealpy_path = os.path.normpath(os.path.join(
                os.path.dirname(__file__), '..', '..', '..', '..', '..', '..', '..', 'run', 'mealpy-3.0.1'))
            sys.path.insert(0, mealpy_path)
            from mealpy.swarm_based.PSO import ImprovedPSO

        params = {k: v for k, v in self.params.items()
                  if k in ('epoch', 'pop_size', 'c1', 'c2', 'w_min', 'w_max', 'eta')}
        model = ImprovedPSO(**params)
        t0 = time.time()
        sol = model.solve(problem)
        runtime = time.time() - t0
        self._last_history = model.history.list_global_best_fit
        return sol.solution, sol.target.fitness, runtime
