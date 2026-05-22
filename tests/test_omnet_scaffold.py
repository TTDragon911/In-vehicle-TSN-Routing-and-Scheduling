import importlib.util
from pathlib import Path


def _load_scaffold_module():
    root = Path(__file__).resolve().parents[1]
    script_path = root / "scripts" / "scaffold_omnet_replay.py"
    spec = importlib.util.spec_from_file_location("scaffold_omnet_replay", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_omnet_replay_node_scaffold_models_lightweight_tsn_queues():
    scaffold = _load_scaffold_module()

    header = scaffold.TSN_REPLAY_NODE_H
    source = scaffold.TSN_REPLAY_NODE_CC
    controller = scaffold.CSV_REPLAY_CONTROLLER_CC

    assert "struct PortQueueState" in header
    assert "std::deque<cPacket *>" in header
    assert "enqueuePacket" in header
    assert "tryTransmitFromPort" in header
    assert "queueIndexFromPriority" in source
    assert "g_totalQueueDelayUs" in source
    assert "g_totalTransmissionDelayUs" in source
    assert "recordScalar(\"avgQueueDelayUs\"" in source
    assert "recordScalar(\"avgTransmissionDelayUs\"" in source
    assert "packet->addPar(\"priority\")" in controller


def test_omnet_replay_node_casts_simtime_units_for_omnet_62_clang():
    scaffold = _load_scaffold_module()
    source = scaffold.TSN_REPLAY_NODE_CC

    assert "const double nowUs = static_cast<double>(simTime().inUnit(SIMTIME_US));" in source
    assert "packet->addPar(\"queuedAtUs\") = nowUs;" in source
    assert "packet->par(\"queuedAtUs\") = nowUs;" in source
    assert "static_cast<double>((finishTime - simTime()).inUnit(SIMTIME_US))" in source


def test_omnet_replay_controller_releases_packets_at_first_gcl_window():
    scaffold = _load_scaffold_module()

    header = scaffold.CSV_REPLAY_CONTROLLER_H
    source = scaffold.CSV_REPLAY_CONTROLLER_CC

    assert "std::map<int, cMessage *> injectionMsgs" in header
    assert "findFirstHopReleaseTimeUs" in header
    assert "scheduleFlowInjections" in source
    assert "injectOneReplayPacket" in source
    assert "scheduleAt(SimTime(releaseUs, SIMTIME_US), injectMsg);" in source
    assert "msg->hasPar(\"flowId\")" in source


def test_omnet_replay_uses_offline_100mbps_link_rate():
    scaffold = _load_scaffold_module()

    assert "double linkRateBps = default(100000000)" in scaffold.CSV_REPLAY_CONTROLLER_NED
    assert "datarate = 100Mbps" in scaffold.VEHICLE_TSN_REPLAY_NED
    assert "*.controller.linkRateBps = 100000000" in scaffold.OMNETPP_INI
