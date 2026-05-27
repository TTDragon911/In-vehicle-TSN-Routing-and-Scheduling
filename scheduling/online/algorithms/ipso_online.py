"""
IPSO在线自适应调度（对比算法）

将第三章的离线IPSO静态调度思想应用于在线场景：
每次动态事件触发后，重新对目标流执行完整IPSO优化。
与DA-MPPO的区别：无预训练参数，每次事件独立求解，时延较高。
"""

import numpy as np, time, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from .base import BaseOnlineScheduler
from .da_mppo import execute_schedule
from network.tsn_protocol import calc_transmission_us
from network.topology import get_active_graph
from scheduling.online.time_offset import offset_index_to_us
from config import BW_BACKBONE_BPS, PHI_FIXED


class IPSOOnlineBaseline(BaseOnlineScheduler):
    """
    IPSO静态重调度：动态事件触发后对目标流集合重新执行完整优化。
    不保留历史调度状态，每次独立优化（因此推理延迟显著高于RL方法）。
    """

    def __init__(self, seed=42):
        super().__init__(name='IPSO', seed=seed)

    def train(self, n_epochs=0, steps_per_epoch=0, **kw):
        """IPSO为启发式算法，无需预训练"""
        self.trained = True
        print("[IPSO] 无需预训练，跳过")

    def online_inference(self, target_flows, dep_matrix, flow_index,
                         slot_matrix, scheduled_info, failed_edge=None) -> dict:
        """
        对每个在线目标流重新执行小规模 IPSO 搜索。

        该基线不进行神经网络预训练，而是在事件到达后即时搜索可行偏移量，因此
        可作为在线推理时延较高但无需训练的启发式对照。
        """

        if failed_edge:
            from network.topology import mark_link_failed
            mark_link_failed(self.G, *failed_edge)

        sorted_flows = sorted(target_flows, key=lambda f: f.get('priority',0), reverse=True)
        results = {}

        for flow_i in sorted_flows:
            src, dst = flow_i['src'], flow_i['dst']
            active_G = get_active_graph(self.G)
            import networkx as nx
            try:
                path = nx.shortest_path(active_G, src, dst)
            except Exception:
                results[flow_i['flow_id']] = {
                    'success': False, 'e2e_us': None, 'inference_us': 0.0}
                continue

            size    = flow_i['size_bytes']
            per_us  = flow_i.get('period_us') or 20000
            phi_i   = max(int(per_us), 1)

            # 使用IPSO搜索最优时隙偏移
            best_delta = 0
            best_ok    = False
            t0_total   = time.time()

            try:
                mealpy_path = os.path.normpath(os.path.join(
                    os.path.dirname(__file__),
                    '..','..','..','..','run','mealpy-3.0.1'))
                if mealpy_path not in sys.path:
                    sys.path.insert(0, mealpy_path)
                from mealpy.swarm_based.PSO import ImprovedPSO
                from mealpy.utils.problem import Problem
                from mealpy.utils.space import FloatVar

                def obj(solution):
                    """评价候选偏移量是否与当前 SlotMatrix 发生链路冲突。"""

                    delta = int(solution[0])
                    cur = float(delta)
                    for i in range(len(path)-1):
                        edge = (path[i], path[i+1])
                        bw   = self.G[path[i]][path[i+1]].get('bandwidth', BW_BACKBONE_BPS)
                        tr   = calc_transmission_us(size, bw)
                        if slot_matrix.is_conflict(edge, cur, cur+tr):
                            return 1e6
                        cur += tr
                    return 0.0

                prob  = Problem(obj_func=obj, bounds=[FloatVar(0.0, float(phi_i))],
                                minmax='min', log_to='none')
                model = ImprovedPSO(epoch=20, pop_size=30, c1=1.2, c2=2.0,
                                    w_min=0.2, w_max=0.7, eta=0.1)
                sol   = model.solve(prob)
                best_delta = int(sol.solution[0])
            except Exception:
                best_delta = 0

            ok, e2e, recs = execute_schedule(
                flow_i, 0, best_delta, [path], slot_matrix, self.G)
            if not ok:
                for offset_idx in range(PHI_FIXED):
                    fallback_delta = offset_index_to_us(flow_i, offset_idx, PHI_FIXED)
                    ok, e2e, recs = execute_schedule(
                        flow_i, 0, fallback_delta, [path], slot_matrix, self.G)
                    if ok:
                        best_delta = fallback_delta
                        break
            inf_us = (time.time() - t0_total) * 1e6

            if ok:
                scheduled_info[flow_i['flow_id']] = {
                    'path': path, 'start_us': float(best_delta),
                    'end_us': float(best_delta)+e2e, 'records': recs}

            results[flow_i['flow_id']] = {
                'success': ok, 'e2e_us': e2e if ok else None,
                'inference_us': inf_us}

        return results
