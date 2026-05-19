import sys
from pathlib import Path

import numpy as np

from config import OFFLINE_BANDWIDTH_BPS
from data.data_generator import generate_flowset_csv
from network.topology import VCC, build_invehicle_topology
from network.flow_model import generate_burst_tt_flow
from network.topology import get_end_systems
from scheduling.offline.algorithms.lbkprga import LBKPRGAScheduler
from scheduling.offline.dep_matrix import generate_dep_matrix
from scheduling.offline.gcl_optimizer import (
    calculate_success_rate,
    compute_lcm,
    generate_gcl,
    make_objective_function,
)
from scheduling.online.algorithms import ALGORITHM_REGISTRY as ONLINE_ALGORITHMS
from scheduling.online.slot_matrix import SlotMatrix


def test_generate_300_flow_dataset_matches_thesis_scale(tmp_path):
    """论文图3-7/3-8包含300条流，这里验证数据生成入口不会漏掉该规模。"""
    flows_df = generate_flowset_csv(300, str(tmp_path / "300flows"), seed=42)

    assert len(flows_df) == 300
    assert ((flows_df["src"] == VCC) | (flows_df["dst"] == VCC)).any()
    assert set(flows_df["traffic_kind"]) == {"BE"}


def test_lbkprga_smoke_runs_with_small_budget(tmp_path):
    """用极小预算跑通LB-KPR路由和GA调度，正式实验仍使用config中的30x100预算。"""
    root = Path(__file__).resolve().parents[1]
    mealpy_path = root.parent / "run" / "mealpy-3.0.1"
    if str(mealpy_path) not in sys.path:
        sys.path.insert(0, str(mealpy_path))

    from mealpy.utils.problem import Problem
    from mealpy.utils.space import FloatVar

    flows_df = generate_flowset_csv(8, str(tmp_path / "8flows"), seed=2026)
    rel_mat = generate_dep_matrix(flows_df, seed=2026)
    flow_index = {int(row["flow_id"]): idx for idx, row in flows_df.iterrows()}
    lcm_ms = float(compute_lcm([int(p) for p in flows_df["period"].unique()]))

    obj_fn = make_objective_function(
        flows_df,
        rel_mat,
        flow_index,
        lcm_ms,
        OFFLINE_BANDWIDTH_BPS,
    )
    bounds = [
        FloatVar(lb=0.0, ub=float(row["period"]))
        for _, row in flows_df.iterrows()
    ]
    problem = Problem(obj_func=obj_fn, bounds=bounds, minmax="min")

    scheduler = LBKPRGAScheduler(
        flows_df=flows_df,
        G=build_invehicle_topology(),
        rel_mat=rel_mat,
        flow_index=flow_index,
        lcm_ms=lcm_ms,
        epoch=1,
        pop_size=10,
    )
    sol, fitness, runtime = scheduler.solve(problem)
    routed_df = scheduler.get_modified_flows_df()
    gcl, _ = generate_gcl(sol, routed_df, flow_index, OFFLINE_BANDWIDTH_BPS, lcm_ms)

    assert len(sol) == len(flows_df)
    assert fitness >= 0
    assert runtime >= 0
    assert routed_df["path"].map(lambda path: len(path) >= 2).all()
    assert calculate_success_rate(gcl, len(routed_df)) >= 0


def test_ch4_online_algorithms_smoke_train_and_infer():
    """最小化跑通第四章所有在线算法的train和online_inference接口。"""
    graph = build_invehicle_topology()
    dep_matrix = np.zeros((0, 0), dtype=int)
    flow_index = {}
    rng = np.random.default_rng(2026)
    event_flow = generate_burst_tt_flow(10000, get_end_systems(graph), rng)

    for name, cls in ONLINE_ALGORITHMS.items():
        scheduler = cls(seed=2026)
        scheduler.G = build_invehicle_topology()
        scheduler.train(
            n_epochs=1,
            steps_per_epoch=2,
            static_flows=[],
            dep_matrix=dep_matrix,
        )

        result = scheduler.online_inference(
            [dict(event_flow)],
            dep_matrix,
            flow_index,
            SlotMatrix(),
            {},
            failed_edge=None,
        )

        assert event_flow["flow_id"] in result, name
        assert "success" in result[event_flow["flow_id"]], name
        assert "inference_us" in result[event_flow["flow_id"]], name
