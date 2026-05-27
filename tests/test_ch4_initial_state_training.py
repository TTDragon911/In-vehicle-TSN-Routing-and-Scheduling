import importlib
import sys
import types

import numpy as np

from network.topology import VCC, build_invehicle_topology
from scheduling.online.slot_matrix import SlotMatrix


def test_train_all_methods_forwards_ch3_initial_slot_and_schedule(monkeypatch):
    fake_algorithms = types.SimpleNamespace(
        ALGORITHM_REGISTRY={},
        PROPOSED_ALGORITHM="DUMMY",
    )
    monkeypatch.setitem(
        sys.modules,
        "scheduling.online.algorithms",
        fake_algorithms,
    )
    sys.modules.pop("experiments.ch4_online_exp", None)
    ch4 = importlib.import_module("experiments.ch4_online_exp")

    captured = {}

    class DummyScheduler:
        def __init__(self, seed=42):
            self.seed = seed
            self.G = None

        def train(self, n_epochs, steps_per_epoch, static_flows=None,
                  dep_matrix=None, initial_slot=None, initial_sched=None):
            captured["initial_slot"] = initial_slot
            captured["initial_sched"] = initial_sched
            return None

    graph = build_invehicle_topology()
    static_flows = [
        {"flow_id": 0, "src": VCC, "dst": 1, "path": [VCC, 1]},
    ]
    dep_matrix = np.zeros((1, 1), dtype=int)
    initial_slot = SlotMatrix()
    initial_sched = {0: {"path": [VCC, 1], "start_us": 0.0, "end_us": 1.0}}

    monkeypatch.setattr(ch4, "ALGORITHM_REGISTRY", {"DUMMY": DummyScheduler})

    ch4.train_all_methods(
        graph,
        static_flows,
        dep_matrix,
        seed=2026,
        initial_slot=initial_slot,
        initial_sched=initial_sched,
    )

    assert captured["initial_slot"] is initial_slot
    assert captured["initial_sched"] is initial_sched
