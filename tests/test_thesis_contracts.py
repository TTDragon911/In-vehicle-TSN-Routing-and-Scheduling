import json

import pandas as pd

from network.topology import (
    VCC,
    build_invehicle_topology,
    get_control_destinations,
    get_control_sources,
    get_thesis_flow_nodes,
)
from network.flow_model import generate_random_flows
from network.tsn_protocol import calc_transmission_us
from thesis_profile import (
    CH3_THESIS_FLOWS,
    CH3_THESIS_TARGETS,
    CH4_THESIS_TARGETS,
    THESIS_PROFILE,
    export_thesis_targets,
)
from config import BW_BACKBONE_BPS, ETH_OVERHEAD_BYTES, N_QUEUES, PROP_DELAY_US_PER_M, SW_PROC_DELAY_US
from data.data_generator import generate_topology_csv
from experiments.ch3_offline_exp import export_ch4_initial_state
from scheduling.offline.dep_matrix import generate_dep_matrix
from scheduling.offline.racfp import RACFP


def test_thesis_topology_exposes_vcc_and_control_nodes():
    graph = build_invehicle_topology()

    assert graph.number_of_nodes() == 25
    assert VCC in get_thesis_flow_nodes(graph)
    assert VCC in get_control_sources(graph)
    assert get_control_destinations(graph)


def test_chapter3_flow_generation_allows_vcc_and_constrains_control_flows():
    graph = build_invehicle_topology()
    flows = generate_random_flows(
        80,
        get_thesis_flow_nodes(graph),
        seed=7,
        profile=THESIS_PROFILE,
        graph=graph,
    )

    assert any(flow.src == VCC or flow.dst == VCC for flow in flows)
    assert all(getattr(flow, "traffic_kind", "TT") == "TT" for flow in flows)
    assert all(flow.deadline_ms is not None for flow in flows)
    assert all(flow.deadline_ms <= flow.period_ms for flow in flows)

    control_sources = set(get_control_sources(graph))
    control_destinations = set(get_control_destinations(graph))
    control_flows = [flow for flow in flows if flow.service_type == "control"]
    assert control_flows
    assert all(flow.src in control_sources for flow in control_flows)
    assert all(flow.dst in control_destinations for flow in control_flows)
    assert all(flow.size_bytes <= 64 for flow in control_flows)
    assert all(flow.period_ms <= 20 for flow in control_flows)
    assert all(flow.deadline_ms == 1.0 for flow in control_flows)

    media_flows = [flow for flow in flows if flow.service_type in {"camera", "radar", "sensor"}]
    assert media_flows
    assert all(flow.deadline_ms <= flow.period_ms for flow in media_flows)
    assert all(flow.period_ms <= 20 for flow in media_flows)

    periodic_tt_flows = [flow for flow in flows if flow.service_type == "periodic_tt"]
    assert periodic_tt_flows
    assert all(flow.deadline_ms <= flow.period_ms for flow in periodic_tt_flows)


def test_thesis_targets_have_original_values(tmp_path):
    assert CH3_THESIS_FLOWS == [50, 100, 150, 200, 250, 300]
    assert CH3_THESIS_TARGETS["success_racfp"]["IPSO"][-1] == 0.85
    assert CH3_THESIS_TARGETS["runtime_racfp"]["IPSO"][-1] == 205.4746354
    assert CH4_THESIS_TARGETS["burst_success"]["DA-MPPO"]["mean"] == 0.842
    assert CH4_THESIS_TARGETS["failure_recovery_us"]["IPSO"]["mean"] == 18200

    export_thesis_targets(tmp_path)
    assert (tmp_path / "ch3_success_rate_thesis.csv").exists()
    assert (tmp_path / "ch4_burst_success_thesis.csv").exists()


def test_payload_size_is_transmission_frame_size_by_default():
    assert ETH_OVERHEAD_BYTES == 0
    assert PROP_DELAY_US_PER_M == 0
    assert SW_PROC_DELAY_US == 0
    assert calc_transmission_us(50, 1_000_000_000) == 1


def test_topology_csv_defaults_follow_config(tmp_path):
    generate_topology_csv(str(tmp_path))
    topo_df = pd.read_csv(tmp_path / "1_topo.csv")

    assert BW_BACKBONE_BPS in set(topo_df["rate"])
    assert set(topo_df["q_num"]) == {N_QUEUES}
    assert set(topo_df["t_proc"]) == {SW_PROC_DELAY_US}
    assert set(topo_df["t_prop"]) == {PROP_DELAY_US_PER_M * 5.0}


def test_ch3_export_ch4_initial_state_marks_failed_flows_as_degraded_be(tmp_path):
    flows_df = pd.DataFrame(
        [
            {
                "flow_id": 0,
                "src": VCC,
                "dst": 1,
                "size": 64,
                "period": 20,
                "deadline": 100,
                "priority": 1,
                "path": "[0, 1]",
                "tc": 1,
                "traffic_kind": "TT",
                "service_type": "control",
            },
            {
                "flow_id": 1,
                "src": VCC,
                "dst": 2,
                "size": 64,
                "period": 20,
                "deadline": 100,
                "priority": 1,
                "path": "[0, 2]",
                "tc": 1,
                "traffic_kind": "TT",
                "service_type": "control",
            },
        ]
    )
    gcl = [
        {
            "flow_id": 0,
            "start_segment": VCC,
            "end_segment": 1,
            "start_time_ms": 0.0,
            "end_time_ms": 0.001,
        }
    ]

    out_path = export_ch4_initial_state(flows_df, gcl, [[0, 0], [0, 0]], tmp_path)
    payload = json.loads(out_path.read_text(encoding="utf-8"))

    assert payload["scheduled_flow_ids"] == [0]
    assert payload["degraded_be_flow_ids"] == [1]
    assert payload["flows"][0]["type"] == "TT"
    assert payload["flows"][1]["type"] == "BE"


def test_dep_generation_creates_multiple_business_chains_not_one_giant_chain():
    graph = build_invehicle_topology()
    flows = generate_random_flows(
        50,
        get_thesis_flow_nodes(graph),
        seed=42,
        profile=THESIS_PROFILE,
        graph=graph,
    )
    flows_df = pd.DataFrame([flow.to_dict() for flow in flows])
    dep_matrix = generate_dep_matrix(flows_df, seed=42)

    result = RACFP().run(flows_df, dep_matrix)

    assert result["n_chains"] >= 4
    assert result["n_unrelated"] >= 5
    assert result["n_flows_in_chains"] < 45


def test_racfp_sorts_chains_and_single_flows_as_one_priority_queue():
    flows_df = pd.DataFrame(
        [
            {"flow_id": 0, "size": 64, "deadline": 20, "priority": 7},
            {"flow_id": 1, "size": 64, "deadline": 20, "priority": 7},
            {"flow_id": 2, "size": 1500, "deadline": 5, "priority": 0},
        ]
    )
    dep_matrix = [
        [0, 1, 0],
        [-1, 0, 0],
        [0, 0, 0],
    ]

    result = RACFP().run(flows_df, dep_matrix)

    assert result["scheduling_order"][0] == [2]


def test_avm_camera_flows_to_vcc_create_collaborative_dependency():
    flows_df = pd.DataFrame(
        [
            {
                "flow_id": 0,
                "src": 13,
                "dst": VCC,
                "size": 1500,
                "period": 10,
                "deadline": 10,
                "priority": 6,
                "service_type": "camera",
            },
            {
                "flow_id": 1,
                "src": 19,
                "dst": VCC,
                "size": 1500,
                "period": 10,
                "deadline": 10,
                "priority": 6,
                "service_type": "camera",
            },
            {
                "flow_id": 2,
                "src": 1,
                "dst": VCC,
                "size": 64,
                "period": 10,
                "deadline": 10,
                "priority": 7,
                "service_type": "control",
            },
        ]
    )

    dep_matrix = generate_dep_matrix(flows_df, seed=42)

    assert dep_matrix[0, 1] == 2
    assert dep_matrix[1, 0] == 2
    assert dep_matrix[0, 2] == 0
    assert dep_matrix[2, 0] == 0
