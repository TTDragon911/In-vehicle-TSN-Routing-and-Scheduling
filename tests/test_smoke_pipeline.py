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
from experiments.ch4_online_exp import EventGenerator, expand_dep_matrix_for_dynamic_flow
from experiments.ch3_offline_exp import _merge_new_link_schedule


def test_dep_matrix_sequence_dependency_uses_dst_to_src_chain():
    """顺序依赖来自业务链：前序流的目的节点，是后续流的源节点。"""
    flows = [
        {"flow_id": 0, "src": 13, "dst": 1},
        {"flow_id": 1, "src": 1, "dst": 23},
        {"flow_id": 2, "src": 13, "dst": 2},
    ]

    dep_matrix = generate_dep_matrix(flows, lambda_val=1.0, seed=42)

    assert dep_matrix[0, 1] == 1
    assert dep_matrix[1, 0] == -1
    assert dep_matrix[0, 2] == 0
    assert dep_matrix[2, 0] == 0


def test_generate_300_flow_dataset_matches_thesis_scale(tmp_path):
    """包含300条流。"""
    flows_df = generate_flowset_csv(300, str(tmp_path / "300flows"), seed=42)

    assert len(flows_df) == 300
    assert ((flows_df["src"] == VCC) | (flows_df["dst"] == VCC)).any()
    assert set(flows_df["traffic_kind"]) == {"TT"}


def test_racfp_schedule_merge_does_not_duplicate_initial_occupancy():
    global_schedule = {(0, 1): [(0.0, 0.1)]}
    returned_schedule = {(0, 1): [(0.0, 0.1), (0.2, 0.3)]}

    _merge_new_link_schedule(global_schedule, returned_schedule)

    assert global_schedule == {(0, 1): [(0.0, 0.1), (0.2, 0.3)]}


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


def test_ch4_dynamic_tt_flow_parameters_follow_thesis_ranges():
    graph = build_invehicle_topology()
    rng = np.random.default_rng(2026)
    flows = [
        generate_burst_tt_flow(i, get_end_systems(graph), rng, graph=graph)
        for i in range(100)
    ]

    control_flows = [flow for flow in flows if flow.get("service_type") == "control"]
    assert control_flows
    assert all(flow["size_bytes"] <= 64 for flow in control_flows)
    assert all(flow["period_us"] <= 20_000 for flow in control_flows)
    assert all(flow["deadline_us"] == 1000 for flow in control_flows)

    for flow in flows:
        assert flow["type"] == "TT"
        assert flow["deadline_us"] <= flow["period_us"]
        if flow.get("service_type") in {"camera", "radar", "sensor"}:
            assert flow["period_us"] <= 20_000
            assert flow["size_bytes"] <= 1500


def test_ch4_dynamic_events_use_8_to_2_tt_be_ratio_and_update_dep_matrix():
    graph = build_invehicle_topology()
    generator = EventGenerator(
        prob_tt=0.8, prob_be=0.2, prob_link_fail=0.0, seed=2026)
    events = [generator.next_event(graph, get_end_systems(graph)) for _ in range(100)]
    types = [event["flows"][0]["type"] for event in events]

    assert types.count("TT") == 80
    assert types.count("BE") == 20

    static_flows = [
        {"flow_id": 0, "src": VCC, "dst": 1, "size_bytes": 64, "period_us": 5000, "deadline_us": 5000, "priority": 7},
    ]
    dep_matrix = np.zeros((1, 1), dtype=int)
    flow_index = {0: 0}
    dynamic_flow = {"flow_id": 100, "src": VCC, "dst": 1, "size_bytes": 128, "period_us": 10000, "deadline_us": 10000, "priority": 7}

    updated, updated_index = expand_dep_matrix_for_dynamic_flow(
        dep_matrix,
        flow_index,
        dynamic_flow,
        static_flows,
    )

    assert updated.shape == (2, 2)
    assert updated_index[100] == 1
    assert updated[1, 0] != 0 or updated[0, 1] != 0


def test_ch4_failure_events_use_7_to_3_link_node_ratio():
    graph = build_invehicle_topology()
    generator = EventGenerator(
        prob_tt=0.0, prob_be=0.0,
        prob_link_fail=0.7, prob_node_fail=0.3,
        seed=2026,
    )
    events = [generator.next_event(graph, get_end_systems(graph)) for _ in range(100)]

    assert sum(1 for event in events if event["type"] == "link_failure") == 70
    assert sum(1 for event in events if event["type"] == "node_failure") == 30
    assert all(not event["flows"] for event in events)
    assert all(event["failed_edges"] for event in events)


def test_ch4_dynamic_dep_update_uses_dst_to_src_chain_not_same_source():
    static_flows = [
        {"flow_id": 0, "src": 13, "dst": 1, "type": "TT"},
        {"flow_id": 1, "src": 13, "dst": 2, "type": "TT"},
    ]
    dep_matrix = np.zeros((2, 2), dtype=int)
    flow_index = {0: 0, 1: 1}
    dynamic_flow = {"flow_id": 100, "src": 1, "dst": 23, "type": "TT"}

    updated, updated_index = expand_dep_matrix_for_dynamic_flow(
        dep_matrix,
        flow_index,
        dynamic_flow,
        static_flows,
    )

    dyn_idx = updated_index[100]
    assert updated[0, dyn_idx] == 1
    assert updated[dyn_idx, 0] == -1
    assert updated[1, dyn_idx] == 0
    assert updated[dyn_idx, 1] == 0
