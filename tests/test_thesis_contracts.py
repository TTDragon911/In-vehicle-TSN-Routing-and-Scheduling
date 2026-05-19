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
from thesis_profile import (
    CH3_THESIS_FLOWS,
    CH3_THESIS_TARGETS,
    CH4_THESIS_TARGETS,
    THESIS_PROFILE,
    export_thesis_targets,
)
from experiments.ch3_offline_exp import export_ch4_initial_state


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
    assert all(getattr(flow, "traffic_kind", "BE") == "BE" for flow in flows)

    control_sources = set(get_control_sources(graph))
    control_destinations = set(get_control_destinations(graph))
    control_flows = [flow for flow in flows if flow.service_type == "control"]
    assert control_flows
    assert all(flow.src in control_sources for flow in control_flows)
    assert all(flow.dst in control_destinations for flow in control_flows)
    assert all(flow.size_bytes <= 64 for flow in control_flows)


def test_thesis_targets_have_original_values(tmp_path):
    assert CH3_THESIS_FLOWS == [50, 100, 150, 200, 250, 300]
    assert CH3_THESIS_TARGETS["success_racfp"]["IPSO"][-1] == 0.85
    assert CH3_THESIS_TARGETS["runtime_racfp"]["IPSO"][-1] == 205.4746354
    assert CH4_THESIS_TARGETS["burst_success"]["DA-MPPO"]["mean"] == 0.842
    assert CH4_THESIS_TARGETS["failure_recovery_us"]["IPSO"]["mean"] == 18200

    export_thesis_targets(tmp_path)
    assert (tmp_path / "ch3_success_rate_thesis.csv").exists()
    assert (tmp_path / "ch4_burst_success_thesis.csv").exists()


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
                "traffic_kind": "BE",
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
                "traffic_kind": "BE",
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
    assert payload["flows"][1]["type"] == "BE"
