import networkx as nx
import numpy as np

from config import CH4_N_STATIC_FLOWS, PHI_FIXED
from data.data_generator import load_or_generate_flows
from network.flow_model import generate_burst_tt_flow
from network.topology import build_invehicle_topology, get_active_graph, get_end_systems
from scheduling.offline.dep_matrix import generate_dep_matrix
from scheduling.online.da_mask import generate_mask
from scheduling.online.slot_matrix import build_initial_slot_matrix
from scheduling.online.time_offset import action_to_path_offset, offset_index_to_us


def _candidate_paths(G, src, dst, k=3):
    active = get_active_graph(G)
    try:
        return [list(p) for _, p in zip(range(k), nx.shortest_simple_paths(active, src, dst))]
    except Exception:
        return []


def test_action_offset_index_maps_to_period_fraction():
    flow = {"period_us": 10000}

    assert action_to_path_offset(123, phi=100) == (1, 23)
    assert offset_index_to_us(flow, 0, phi=100) == 0
    assert offset_index_to_us(flow, 1, phi=100) == 100
    assert offset_index_to_us(flow, 99, phi=100) == 9900


def test_initial_slot_matrix_uses_period_wide_offsets():
    G = build_invehicle_topology()
    static_flows = load_or_generate_flows(G, n=CH4_N_STATIC_FLOWS, seed=42)

    slot, scheduled = build_initial_slot_matrix(static_flows, G)
    starts = [s for intervals in slot.occupancy.values() for (s, _) in intervals]

    assert len(scheduled) == CH4_N_STATIC_FLOWS
    assert max(starts) > 500


def test_da_mask_has_feasible_actions_for_burst_flows():
    G = build_invehicle_topology()
    static_flows = load_or_generate_flows(G, n=CH4_N_STATIC_FLOWS, seed=42)
    slot, scheduled = build_initial_slot_matrix(static_flows, G)
    dep_matrix = generate_dep_matrix(static_flows, seed=42)
    flow_index = {flow["flow_id"]: idx for idx, flow in enumerate(static_flows)}

    rng = np.random.default_rng(1000)
    end_systems = get_end_systems(G)

    legal_counts = []
    for idx in range(20):
        flow = generate_burst_tt_flow(30000 + idx, end_systems, rng, graph=G)
        paths = _candidate_paths(G, flow["src"], flow["dst"], k=3)
        mask, _ = generate_mask(
            flow,
            paths,
            slot,
            dep_matrix,
            flow_index,
            scheduled,
            G,
            K=3,
            phi_override=PHI_FIXED,
        )
        legal_counts.append(int((mask == 0).sum()))

    assert min(legal_counts) > 0


def test_da_mask_enforces_reverse_sequence_dependency():
    flow = {
        "flow_id": 1,
        "src": 0,
        "dst": 1,
        "size_bytes": 64,
        "period_us": 1000,
    }
    dep_matrix = np.array([[0, 1], [-1, 0]], dtype=int)
    flow_index = {0: 0, 1: 1}
    scheduled = {
        0: {
            "path": [0, 1],
            "start_us": 500.0,
            "end_us": 600.0,
            "records": [((0, 1), 500.0, 600.0)],
        }
    }

    class EmptySlot:
        occupancy = {}

        def is_conflict(self, edge, start_us, end_us):
            return False

    G = nx.Graph()
    G.add_edge(0, 1, bandwidth=100_000_000)

    mask, _ = generate_mask(
        flow,
        [[0, 1]],
        EmptySlot(),
        dep_matrix,
        flow_index,
        scheduled,
        G,
        K=1,
        phi_override=10,
    )

    assert mask[0, 5] != 0
    assert mask[0, 6] == 0
