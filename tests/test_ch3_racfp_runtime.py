import numpy as np
import pandas as pd

import experiments.ch3_offline_exp as ch3
from experiments.ch3_offline_exp import _run_racfp_sequential
from config import DEFAULT_EPOCH, DEFAULT_POP_SIZE
from scheduling.offline.gcl_optimizer import generate_gcl
from scheduling.offline.racfp import calculate_scheduling_units_priority


def test_racfp_priority_treats_larger_priority_as_more_urgent():
    flows_df = pd.DataFrame([
        {"flow_id": 0, "size": 64, "deadline": 10, "priority": 1},
        {"flow_id": 1, "size": 64, "deadline": 10, "priority": 7},
    ])

    sorted_units, _ = calculate_scheduling_units_priority([[0], [1]], flows_df)

    assert sorted_units[0] == [1]


def test_generate_gcl_uses_positional_flow_index_not_dataframe_label():
    flows_df = pd.DataFrame([
        {"flow_id": 10, "path": [0, 1], "size": 64, "period": 5, "deadline": 5},
        {"flow_id": 11, "path": [1, 2], "size": 64, "period": 10, "deadline": 10},
    ], index=[100, 101])

    gcl, _ = generate_gcl(
        [0.0, 0.0],
        flows_df,
        {10: 0, 11: 1},
        bandwidth_bps=100_000_000,
        lcm=10,
    )

    assert {entry["flow_id"] for entry in gcl} == {10, 11}


def test_racfp_low_risk_singleton_units_use_direct_insertion(monkeypatch):
    class FailingScheduler:
        def solve(self, problem):
            raise AssertionError("singleton units should not run the optimizer")

        def get_fitness_history(self):
            return []

    monkeypatch.setitem(ch3.ALGORITHM_REGISTRY, "IPSO", FailingScheduler)

    flows_df = pd.DataFrame([
        {
            "flow_id": 0,
            "src": 0,
            "dst": 1,
            "path": [0, 1],
            "size": 64,
            "period": 100,
            "deadline": 100,
            "priority": 1,
        },
        {
            "flow_id": 1,
            "src": 0,
            "dst": 1,
            "path": [0, 1],
            "size": 64,
            "period": 100,
            "deadline": 100,
            "priority": 1,
        },
    ])

    gcl, history, runtime, sol, stats = _run_racfp_sequential(
        "IPSO",
        {"scheduling_order": [[0], [1]]},
        flows_df,
        {0: 0, 1: 1},
        np.zeros((2, 2), dtype=int),
        lcm_ms=100.0,
        racfp_time_s=0.0,
        Problem=object,
        FloatVar=object,
    )

    assert {entry["flow_id"] for entry in gcl} == {0, 1}
    assert history == []
    assert runtime == 0.0
    assert sol[0] == 0.0
    assert sol[1] > sol[0]
    assert stats["n_singleton_greedy"] == 2
    assert stats["n_singleton_optimized"] == 0
    assert stats["n_singleton_fallback"] == 0
    assert stats["n_pseudo_singleton_groups"] == 0


def test_racfp_critical_singleton_units_are_grouped_for_optimizer(monkeypatch):
    seen_group_sizes = []

    class RecordingScheduler:
        def __init__(self, **kwargs):
            pass

        def solve(self, problem):
            seen_group_sizes.append(len(problem.kwargs["bounds"]))
            return [0.0, 0.2], 0.0, 0.0

        def get_fitness_history(self):
            return [0.0]

    class DummyProblem:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class DummyFloatVar:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setitem(ch3.ALGORITHM_REGISTRY, "IPSO", RecordingScheduler)

    flows_df = pd.DataFrame([
        {
            "flow_id": 0,
            "src": 0,
            "dst": 3,
            "path": [0, 1, 2, 3],
            "size": 1500,
            "period": 10,
            "deadline": 5,
            "priority": 7,
        },
        {
            "flow_id": 1,
            "src": 3,
            "dst": 0,
            "path": [3, 2, 1, 0],
            "size": 1500,
            "period": 10,
            "deadline": 5,
            "priority": 7,
        },
    ])

    gcl, history, runtime, sol, stats = _run_racfp_sequential(
        "IPSO",
        {"scheduling_order": [[0], [1]]},
        flows_df,
        {0: 0, 1: 1},
        np.zeros((2, 2), dtype=int),
        lcm_ms=10.0,
        racfp_time_s=0.0,
        Problem=DummyProblem,
        FloatVar=DummyFloatVar,
    )

    assert seen_group_sizes == [2]
    assert {entry["flow_id"] for entry in gcl} == {0, 1}
    assert history == [0.0]
    assert sol == [0.0, 0.2]
    assert stats["n_singleton_greedy"] == 0
    assert stats["n_singleton_optimized"] == 2
    assert stats["n_singleton_fallback"] == 0
    assert stats["n_pseudo_singleton_groups"] == 1


def test_racfp_failed_greedy_singleton_falls_back_to_optimizer(monkeypatch):
    class RecordingScheduler:
        def __init__(self, **kwargs):
            pass

        def solve(self, problem):
            return [0.0], 0.0, 0.0

        def get_fitness_history(self):
            return [0.0]

    class DummyProblem:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class DummyFloatVar:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setitem(ch3.ALGORITHM_REGISTRY, "IPSO", RecordingScheduler)
    monkeypatch.setattr(
        ch3,
        "_insert_singleton_flow_earliest",
        lambda chain_df, chain_flow_index, global_link_schedule, lcm_ms: ([-1.0], [], {}),
    )

    flows_df = pd.DataFrame([
        {
            "flow_id": 0,
            "src": 0,
            "dst": 1,
            "path": [0, 1],
            "size": 64,
            "period": 100,
            "deadline": 100,
            "priority": 1,
        },
    ])

    gcl, history, runtime, sol, stats = _run_racfp_sequential(
        "IPSO",
        {"scheduling_order": [[0]]},
        flows_df,
        {0: 0},
        np.zeros((1, 1), dtype=int),
        lcm_ms=100.0,
        racfp_time_s=0.0,
        Problem=DummyProblem,
        FloatVar=DummyFloatVar,
    )

    assert {entry["flow_id"] for entry in gcl} == {0}
    assert history == [0.0]
    assert sol == [0.0]
    assert stats["n_singleton_greedy"] == 0
    assert stats["n_singleton_optimized"] == 1
    assert stats["n_singleton_fallback"] == 1
    assert stats["n_pseudo_singleton_groups"] == 1


def test_racfp_chain_units_use_dimension_adaptive_optimizer_budget(monkeypatch):
    seen_params = []

    class RecordingScheduler:
        def __init__(self, **kwargs):
            seen_params.append(kwargs)

        def solve(self, problem):
            return [0.0, 0.0], 0.0, 0.0

        def get_fitness_history(self):
            return [0.0]

    class DummyProblem:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class DummyFloatVar:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setitem(ch3.ALGORITHM_REGISTRY, "IPSO", RecordingScheduler)

    flows_df = pd.DataFrame([
        {
            "flow_id": 0,
            "src": 0,
            "dst": 1,
            "path": [0, 1],
            "size": 64,
            "period": 10,
            "deadline": 10,
            "priority": 7,
        },
        {
            "flow_id": 1,
            "src": 2,
            "dst": 3,
            "path": [2, 3],
            "size": 64,
            "period": 10,
            "deadline": 10,
            "priority": 7,
        },
    ])

    _, _, _, _, stats = _run_racfp_sequential(
        "IPSO",
        {"scheduling_order": [[0, 1]]},
        flows_df,
        {0: 0, 1: 1},
        np.zeros((2, 2), dtype=int),
        lcm_ms=10.0,
        racfp_time_s=0.0,
        Problem=DummyProblem,
        FloatVar=DummyFloatVar,
    )

    assert seen_params
    assert seen_params[0]["epoch"] < DEFAULT_EPOCH
    assert seen_params[0]["pop_size"] < DEFAULT_POP_SIZE
    assert stats["n_singleton_greedy"] == 0
    assert stats["racfp_optimizer_calls"] == 1
    assert stats["racfp_total_search_budget"] == (
        seen_params[0]["epoch"] * seen_params[0]["pop_size"]
    )


def test_racfp_restarts_are_scale_based_not_algorithm_specific():
    assert ch3._racfp_restarts_for_scale(50) == 3
    assert ch3._racfp_restarts_for_scale(100) == 2
    assert ch3._racfp_restarts_for_scale(300) == 2
