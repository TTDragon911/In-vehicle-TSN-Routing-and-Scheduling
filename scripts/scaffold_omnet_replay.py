"""Scaffold the minimal OMNeT++ replay project for the thesis TSN experiments.

This script writes the OMNeT++ files into the IDE-created ``VehicleTSNReplay``
project.  It intentionally keeps the first closed loop simple:

1. The NED network shows the 25-node in-vehicle topology used in the thesis.
2. A C++ controller reads the exported Python CSV files.
3. The controller injects packets at their source nodes; the nodes forward
   packets hop by hop according to the exported routes.

The real INET queue/gate model can then be added on top of the same input
files.  Keeping this first step small makes it much easier to debug whether
the Python export and OMNeT project wiring are correct.
"""

from __future__ import annotations

import argparse
from pathlib import Path


DEFAULT_PROJECT = Path(
    r"F:\00_ROOT\02_Work_Project\02_Project_TSN\omnet_vehicle_tsn\VehicleTSNReplay"
)


PACKAGE_NED = """package vehicletsnreplay;

@license(LGPL);
"""


TSN_REPLAY_NODE_NED = """package vehicletsnreplay;

//
// 论文车辆 TSN 拓扑中的一个逻辑节点。
//
// 第一阶段中，节点主要用于在 Qtenv 中展示 25 节点拓扑结构；实际流量回放由
// CsvReplayController 读取 Python 导出的 flows/routes/gcl CSV 后完成。
// 后续如果要接入 INET 的以太网队列、门控和转发模块，可以从这里逐步替换。
//
simple TsnReplayNode
{
    parameters:
        int nodeId;          // 与 Python 拓扑中的 node_id 保持一致
        string nodeLabel;    // 例如 VCC、ZCU_FR、SW_FR、Camera_FR
        string nodeType;     // VCC / ZCU / Switch / EndSystem
        @display("i=device/pc");
    gates:
        input replayIn;
        inout ethg[];
}
"""


TSN_REPLAY_NODE_H = """#ifndef __VEHICLETSNREPLAY_TSNREPLAYNODE_H
#define __VEHICLETSNREPLAY_TSNREPLAYNODE_H

#include <omnetpp.h>

#include <map>
#include <set>
#include <vector>

using namespace omnetpp;

class TsnReplayNode : public cSimpleModule
{
  public:
    struct Hop {
        int src = -1;
        int dst = -1;
    };

    struct FlowMeta {
        int flowId = -1;
        int src = -1;
        int dst = -1;
        long sizeBytes = 0;
        double deadlineUs = 0.0;
    };

    struct GclWindow {
        int flowId = -1;
        int src = -1;
        int dst = -1;
        double startUs = 0.0;
        double endUs = 0.0;
    };

    static void resetReplayState();
    static void registerRoute(int flowId, const std::vector<Hop>& hops);
    static void registerFlow(const FlowMeta& flow);
    static void registerGclWindow(const GclWindow& window);
    static int getDeliveredFlows();
    static int getDroppedFlows();
    static int getDeadlineOkFlows();
    static int getMissingRouteDrops();
    static int getInvalidHopDrops();
    static int getRouteMismatchDrops();
    static int getNoGateDrops();
    static int getGclMatchedPackets();
    static int getGclWaitedPackets();
    static int getGclMissPackets();
    static int getGclExpiredPackets();
    static double getGclAvgWaitUs();
    static double getAvgE2eDelayUs();
    static double getMaxE2eDelayUs();

  protected:
    void initialize() override;
    void handleMessage(cMessage *msg) override;
    void finish() override;

  private:
    int nodeId = -1;
    std::map<int, int> gateIndexByNeighbor;
    cOutVector e2eDelayVector;

    void buildNeighborGateMap();
    void forwardPacket(cPacket *packet);
    bool deliverIfArrived(cPacket *packet);
    int currentHopIndex(cPacket *packet) const;
    void setCurrentHopIndex(cPacket *packet, int value) const;
    bool waitForGclWindowOrDrop(cPacket *packet, int flowId, int src, int dst);
};

#endif
"""


TSN_REPLAY_NODE_CC = """#include "TsnReplayNode.h"

#include <algorithm>

Define_Module(TsnReplayNode);

namespace {
    std::map<int, std::vector<TsnReplayNode::Hop>> g_routes;
    std::map<int, TsnReplayNode::FlowMeta> g_flows;
    std::map<std::string, std::vector<TsnReplayNode::GclWindow>> g_gclWindows;
    std::set<int> g_deliveredFlowIds;
    int g_droppedPackets = 0;
    int g_missingRouteDrops = 0;
    int g_invalidHopDrops = 0;
    int g_routeMismatchDrops = 0;
    int g_noGateDrops = 0;
    int g_deadlineOkPackets = 0;
    int g_gclMatchedPackets = 0;
    int g_gclWaitedPackets = 0;
    int g_gclMissPackets = 0;
    int g_gclExpiredPackets = 0;
    double g_gclTotalWaitUs = 0.0;
    double g_sumE2eDelayUs = 0.0;
    double g_maxE2eDelayUs = 0.0;

    std::string gclKey(int flowId, int src, int dst)
    {
        return std::to_string(flowId) + ":" + std::to_string(src) + ":" + std::to_string(dst);
    }
}

void TsnReplayNode::resetReplayState()
{
    g_routes.clear();
    g_flows.clear();
    g_gclWindows.clear();
    g_deliveredFlowIds.clear();
    g_droppedPackets = 0;
    g_missingRouteDrops = 0;
    g_invalidHopDrops = 0;
    g_routeMismatchDrops = 0;
    g_noGateDrops = 0;
    g_deadlineOkPackets = 0;
    g_gclMatchedPackets = 0;
    g_gclWaitedPackets = 0;
    g_gclMissPackets = 0;
    g_gclExpiredPackets = 0;
    g_gclTotalWaitUs = 0.0;
    g_sumE2eDelayUs = 0.0;
    g_maxE2eDelayUs = 0.0;
}

void TsnReplayNode::registerRoute(int flowId, const std::vector<Hop>& hops)
{
    g_routes[flowId] = hops;
}

void TsnReplayNode::registerFlow(const FlowMeta& flow)
{
    g_flows[flow.flowId] = flow;
}

void TsnReplayNode::registerGclWindow(const GclWindow& window)
{
    auto& windows = g_gclWindows[gclKey(window.flowId, window.src, window.dst)];
    windows.push_back(window);
    std::sort(windows.begin(), windows.end(), [](const GclWindow& a, const GclWindow& b) {
        return a.startUs < b.startUs;
    });
}

int TsnReplayNode::getDeliveredFlows()
{
    return static_cast<int>(g_deliveredFlowIds.size());
}

int TsnReplayNode::getDroppedFlows()
{
    return g_droppedPackets;
}

int TsnReplayNode::getDeadlineOkFlows()
{
    return g_deadlineOkPackets;
}

int TsnReplayNode::getMissingRouteDrops()
{
    return g_missingRouteDrops;
}

int TsnReplayNode::getInvalidHopDrops()
{
    return g_invalidHopDrops;
}

int TsnReplayNode::getRouteMismatchDrops()
{
    return g_routeMismatchDrops;
}

int TsnReplayNode::getNoGateDrops()
{
    return g_noGateDrops;
}

int TsnReplayNode::getGclMatchedPackets()
{
    return g_gclMatchedPackets;
}

int TsnReplayNode::getGclWaitedPackets()
{
    return g_gclWaitedPackets;
}

int TsnReplayNode::getGclMissPackets()
{
    return g_gclMissPackets;
}

int TsnReplayNode::getGclExpiredPackets()
{
    return g_gclExpiredPackets;
}

double TsnReplayNode::getGclAvgWaitUs()
{
    if (g_gclWaitedPackets == 0) {
        return 0.0;
    }
    return g_gclTotalWaitUs / static_cast<double>(g_gclWaitedPackets);
}

double TsnReplayNode::getAvgE2eDelayUs()
{
    if (g_deliveredFlowIds.empty()) {
        return 0.0;
    }
    return g_sumE2eDelayUs / static_cast<double>(g_deliveredFlowIds.size());
}

double TsnReplayNode::getMaxE2eDelayUs()
{
    return g_maxE2eDelayUs;
}

void TsnReplayNode::initialize()
{
    nodeId = par("nodeId").intValue();
    e2eDelayVector.setName(("node" + std::to_string(nodeId) + ".realE2eDelayUs").c_str());
    buildNeighborGateMap();

    EV_INFO << "TSN replay node "
            << nodeId
            << " (" << par("nodeLabel").stdstringValue() << ") initialized with "
            << gateIndexByNeighbor.size() << " neighbors\\n";
}

void TsnReplayNode::buildNeighborGateMap()
{
    gateIndexByNeighbor.clear();
    const int ethGateSize = this->gateSize("ethg");
    for (int i = 0; i < ethGateSize; i++) {
        cGate *outGate = gate("ethg$o", i);
        cGate *pathEnd = outGate ? outGate->getPathEndGate() : nullptr;
        if (pathEnd == nullptr) {
            continue;
        }

        cModule *neighbor = pathEnd->getOwnerModule();
        if (neighbor == nullptr || !neighbor->hasPar("nodeId")) {
            continue;
        }
        gateIndexByNeighbor[neighbor->par("nodeId").intValue()] = i;
    }
}

int TsnReplayNode::currentHopIndex(cPacket *packet) const
{
    if (!packet->hasPar("hopIndex")) {
        packet->addPar("hopIndex") = 0;
    }
    return static_cast<int>(packet->par("hopIndex").longValue());
}

void TsnReplayNode::setCurrentHopIndex(cPacket *packet, int value) const
{
    if (!packet->hasPar("hopIndex")) {
        packet->addPar("hopIndex") = value;
    }
    else {
        packet->par("hopIndex") = value;
    }
}

void TsnReplayNode::handleMessage(cMessage *msg)
{
    cPacket *packet = check_and_cast<cPacket *>(msg);

    if (deliverIfArrived(packet)) {
        return;
    }

    forwardPacket(packet);
}

void TsnReplayNode::forwardPacket(cPacket *packet)
{
    const int flowId = static_cast<int>(packet->par("flowId").longValue());
    auto routeIt = g_routes.find(flowId);
    if (routeIt == g_routes.end()) {
        EV_WARN << "Missing route for flow=" << flowId << "\\n";
        g_droppedPackets++;
        g_missingRouteDrops++;
        recordScalar(("drop.missingRoute.flow" + std::to_string(flowId)).c_str(), 1.0);
        delete packet;
        return;
    }

    const auto& hops = routeIt->second;
    int hopIndex = currentHopIndex(packet);
    if (hopIndex < 0 || hopIndex >= static_cast<int>(hops.size())) {
        EV_WARN << "Invalid hop index for flow=" << flowId << " hop=" << hopIndex << "\\n";
        g_droppedPackets++;
        g_invalidHopDrops++;
        recordScalar(("drop.invalidHop.flow" + std::to_string(flowId)).c_str(), hopIndex);
        delete packet;
        return;
    }

    const Hop& hop = hops[hopIndex];
    if (hop.src != nodeId) {
        EV_WARN << "Route mismatch for flow=" << flowId
                << ": packet at node=" << nodeId
                << " but route expects src=" << hop.src << "\\n";
        g_droppedPackets++;
        g_routeMismatchDrops++;
        recordScalar(("drop.routeMismatch.flow" + std::to_string(flowId)).c_str(), nodeId);
        delete packet;
        return;
    }

    auto gateIt = gateIndexByNeighbor.find(hop.dst);
    if (gateIt == gateIndexByNeighbor.end()) {
        EV_WARN << "No gate from node=" << nodeId << " to next hop=" << hop.dst
                << " for flow=" << flowId << "\\n";
        g_droppedPackets++;
        g_noGateDrops++;
        recordScalar(("drop.noGate.flow" + std::to_string(flowId)).c_str(), nodeId * 1000 + hop.dst);
        delete packet;
        return;
    }

    if (!waitForGclWindowOrDrop(packet, flowId, hop.src, hop.dst)) {
        return;
    }

    cGate *outGate = gate("ethg$o", gateIt->second);
    cChannel *channel = outGate->getTransmissionChannel();
    if (channel != nullptr && channel->isTransmissionChannel()) {
        const simtime_t finishTime = channel->getTransmissionFinishTime();
        if (finishTime > simTime()) {
            scheduleAt(finishTime, packet);
            return;
        }
    }

    setCurrentHopIndex(packet, hopIndex + 1);
    send(packet, outGate);
}

bool TsnReplayNode::waitForGclWindowOrDrop(cPacket *packet, int flowId, int src, int dst)
{
    const auto key = gclKey(flowId, src, dst);
    auto windowsIt = g_gclWindows.find(key);
    if (windowsIt == g_gclWindows.end() || windowsIt->second.empty()) {
        EV_WARN << "GCL miss for flow=" << flowId << " link=" << src << "->" << dst << "\\n";
        g_droppedPackets++;
        g_gclMissPackets++;
        recordScalar(("drop.gclMiss.flow" + std::to_string(flowId)).c_str(), src * 1000 + dst);
        delete packet;
        return false;
    }

    const simtime_t now = simTime();
    for (const auto& window : windowsIt->second) {
        const simtime_t start = SimTime(window.startUs, SIMTIME_US);
        const simtime_t end = SimTime(window.endUs, SIMTIME_US);

        if (now >= start && now <= end) {
            g_gclMatchedPackets++;
            return true;
        }
        if (now < start) {
            const double waitUs = (start - now).inUnit(SIMTIME_US);
            g_gclWaitedPackets++;
            g_gclTotalWaitUs += waitUs;
            scheduleAt(start, packet);
            return false;
        }
    }

    const double nowUs = now.inUnit(SIMTIME_US);
    EV_WARN << "No future GCL window for flow=" << flowId
            << " link=" << src << "->" << dst
            << " nowUs=" << nowUs << "\\n";
    g_droppedPackets++;
    g_gclExpiredPackets++;
    recordScalar(("drop.gclExpired.flow" + std::to_string(flowId)).c_str(), src * 1000 + dst);
    delete packet;
    return false;
}

bool TsnReplayNode::deliverIfArrived(cPacket *packet)
{
    const int flowId = static_cast<int>(packet->par("flowId").longValue());
    auto flowIt = g_flows.find(flowId);
    if (flowIt == g_flows.end()) {
        return false;
    }

    const FlowMeta& flow = flowIt->second;
    if (nodeId != flow.dst) {
        return false;
    }

    const double delayUs = (simTime() - packet->getCreationTime()).inUnit(SIMTIME_US);
    const bool deadlineOk = (flow.deadlineUs <= 0.0) || (delayUs <= flow.deadlineUs);

    g_deliveredFlowIds.insert(flowId);
    if (deadlineOk) {
        g_deadlineOkPackets++;
    }
    g_sumE2eDelayUs += delayUs;
    g_maxE2eDelayUs = std::max(g_maxE2eDelayUs, delayUs);

    e2eDelayVector.record(delayUs);
    recordScalar(("flow" + std::to_string(flowId) + ".realE2eDelayUs").c_str(), delayUs);
    recordScalar(("flow" + std::to_string(flowId) + ".realDeadlineOk").c_str(), deadlineOk ? 1.0 : 0.0);

    EV_INFO << "Delivered flow=" << flowId
            << " dstNode=" << nodeId
            << " e2e=" << delayUs << "us"
            << " deadlineOk=" << deadlineOk << "\\n";

    delete packet;
    return true;
}

void TsnReplayNode::finish()
{
    if (nodeId == 0) {
        recordScalar("realDeliveredFlows", getDeliveredFlows());
        recordScalar("realDroppedPackets", getDroppedFlows());
        recordScalar("realDeadlineOkFlows", getDeadlineOkFlows());
        recordScalar("dropMissingRoute", getMissingRouteDrops());
        recordScalar("dropInvalidHop", getInvalidHopDrops());
        recordScalar("dropRouteMismatch", getRouteMismatchDrops());
        recordScalar("dropNoGate", getNoGateDrops());
        recordScalar("gclMatchedPackets", getGclMatchedPackets());
        recordScalar("gclWaitedPackets", getGclWaitedPackets());
        recordScalar("gclMissPackets", getGclMissPackets());
        recordScalar("gclExpiredPackets", getGclExpiredPackets());
        recordScalar("gclAvgWaitUs", getGclAvgWaitUs());
        recordScalar("realAvgE2eDelayUs", getAvgE2eDelayUs());
        recordScalar("realMaxE2eDelayUs", getMaxE2eDelayUs());
    }
}
"""


CSV_REPLAY_CONTROLLER_NED = """package vehicletsnreplay;

//
// CSV 回放控制器。
//
// 它读取第三章导出的 flows.csv、routes.csv、gcl.csv，对每条流按照导出的路径
// 计算逻辑端到端传输时延，并输出 scalar/vector 结果。这里先不引入真实队列和
// 门控阻塞，目的是先验证 Python 结果能被 OMNeT 工程稳定读取并复现实验拓扑。
//
simple CsvReplayController
{
    parameters:
        string flowsFile;
        string routesFile;
        string gclFile;
        double linkRateBps = default(100000000);  // 与论文当前配置保持一致：100 Mbps
        bool verbose = default(true);
        @display("i=block/control");
}
"""


VEHICLE_TSN_REPLAY_NED = """package vehicletsnreplay;

//
// 25-node in-vehicle TSN topology used by the thesis experiments.
//
// The submodule names are intentionally the same as the thesis topology labels
// so that Qtenv can be used directly in the defense/demo:
//   VCC
//   ZCU_FR, ZCU_MR, ZCU_RR, ZCU_FL, ZCU_ML, ZCU_RL
//   SW_FR, SW_MR, SW_RR, SW_RL, SW_ML, SW_FL
//   Camera/Sensor/Actuator end systems
//
network VehicleTsnReplay
{
    types:
        channel TsnLink extends ned.DatarateChannel
        {
            datarate = 100Mbps;
            delay = 0us;
        }

    submodules:
        controller: CsvReplayController {
            @display("p=30,30;i=block/control,grey;is=vs");
        }

        VCC: TsnReplayNode {
            parameters:
                nodeId = 0;
                nodeLabel = "VCC";
                nodeType = "VCC";
            @display("p=600,340;i=device/server");
        }

        ZCU_FR: TsnReplayNode { parameters: nodeId = 1; nodeLabel = "ZCU_FR"; nodeType = "ZCU"; @display("p=760,230;i=device/smallrouter"); }
        ZCU_MR: TsnReplayNode { parameters: nodeId = 2; nodeLabel = "ZCU_MR"; nodeType = "ZCU"; @display("p=760,340;i=device/smallrouter"); }
        ZCU_RR: TsnReplayNode { parameters: nodeId = 3; nodeLabel = "ZCU_RR"; nodeType = "ZCU"; @display("p=760,450;i=device/smallrouter"); }
        ZCU_FL: TsnReplayNode { parameters: nodeId = 4; nodeLabel = "ZCU_FL"; nodeType = "ZCU"; @display("p=440,230;i=device/smallrouter"); }
        ZCU_ML: TsnReplayNode { parameters: nodeId = 5; nodeLabel = "ZCU_ML"; nodeType = "ZCU"; @display("p=440,340;i=device/smallrouter"); }
        ZCU_RL: TsnReplayNode { parameters: nodeId = 6; nodeLabel = "ZCU_RL"; nodeType = "ZCU"; @display("p=440,450;i=device/smallrouter"); }

        SW_FR: TsnReplayNode { parameters: nodeId = 7; nodeLabel = "SW_FR"; nodeType = "Switch"; @display("p=930,205;i=device/switch"); }
        SW_MR: TsnReplayNode { parameters: nodeId = 8; nodeLabel = "SW_MR"; nodeType = "Switch"; @display("p=930,340;i=device/switch"); }
        SW_RR: TsnReplayNode { parameters: nodeId = 9; nodeLabel = "SW_RR"; nodeType = "Switch"; @display("p=930,475;i=device/switch"); }
        SW_FL: TsnReplayNode { parameters: nodeId = 10; nodeLabel = "SW_FL"; nodeType = "Switch"; @display("p=270,205;i=device/switch"); }
        SW_ML: TsnReplayNode { parameters: nodeId = 11; nodeLabel = "SW_ML"; nodeType = "Switch"; @display("p=270,340;i=device/switch"); }
        SW_RL: TsnReplayNode { parameters: nodeId = 12; nodeLabel = "SW_RL"; nodeType = "Switch"; @display("p=270,475;i=device/switch"); }

        Camera_FR: TsnReplayNode { parameters: nodeId = 13; nodeLabel = "Camera_FR"; nodeType = "EndSystem"; @display("p=1110,155;i=device/scanner"); }
        Sensor_FR_1: TsnReplayNode { parameters: nodeId = 14; nodeLabel = "Sensor_FR_1"; nodeType = "EndSystem"; @display("p=1110,220;i=device/cpu"); }
        Sensor_FR_2: TsnReplayNode { parameters: nodeId = 15; nodeLabel = "Sensor_FR_2"; nodeType = "EndSystem"; @display("p=1110,285;i=device/cpu"); }
        Camera_MR: TsnReplayNode { parameters: nodeId = 16; nodeLabel = "Camera_MR"; nodeType = "EndSystem"; @display("p=1110,340;i=device/scanner"); }
        Sensor_RR_1: TsnReplayNode { parameters: nodeId = 17; nodeLabel = "Sensor_RR_1"; nodeType = "EndSystem"; @display("p=1110,430;i=device/cpu"); }
        Camera_RR: TsnReplayNode { parameters: nodeId = 18; nodeLabel = "Camera_RR"; nodeType = "EndSystem"; @display("p=1110,495;i=device/scanner"); }

        Camera_FL: TsnReplayNode { parameters: nodeId = 19; nodeLabel = "Camera_FL"; nodeType = "EndSystem"; @display("p=90,155;i=device/scanner"); }
        Sensor_FL_1: TsnReplayNode { parameters: nodeId = 20; nodeLabel = "Sensor_FL_1"; nodeType = "EndSystem"; @display("p=90,220;i=device/cpu"); }
        Sensor_FL_2: TsnReplayNode { parameters: nodeId = 21; nodeLabel = "Sensor_FL_2"; nodeType = "EndSystem"; @display("p=90,285;i=device/cpu"); }
        Camera_ML: TsnReplayNode { parameters: nodeId = 22; nodeLabel = "Camera_ML"; nodeType = "EndSystem"; @display("p=90,340;i=device/scanner"); }
        Actuator_ML: TsnReplayNode { parameters: nodeId = 23; nodeLabel = "Actuator_ML"; nodeType = "EndSystem"; @display("p=90,405;i=device/card"); }
        Sensor_RL_1: TsnReplayNode { parameters: nodeId = 24; nodeLabel = "Sensor_RL_1"; nodeType = "EndSystem"; @display("p=90,495;i=device/cpu"); }

    connections allowunconnected:
        // VCC to zone controllers.
        VCC.ethg++ <--> TsnLink <--> ZCU_FR.ethg++;
        VCC.ethg++ <--> TsnLink <--> ZCU_MR.ethg++;
        VCC.ethg++ <--> TsnLink <--> ZCU_RR.ethg++;
        VCC.ethg++ <--> TsnLink <--> ZCU_RL.ethg++;
        VCC.ethg++ <--> TsnLink <--> ZCU_ML.ethg++;
        VCC.ethg++ <--> TsnLink <--> ZCU_FL.ethg++;

        // Zone controllers to local switches.
        ZCU_FR.ethg++ <--> TsnLink <--> SW_FR.ethg++;
        ZCU_MR.ethg++ <--> TsnLink <--> SW_MR.ethg++;
        ZCU_RR.ethg++ <--> TsnLink <--> SW_RR.ethg++;
        ZCU_FL.ethg++ <--> TsnLink <--> SW_FL.ethg++;
        ZCU_ML.ethg++ <--> TsnLink <--> SW_ML.ethg++;
        ZCU_RL.ethg++ <--> TsnLink <--> SW_RL.ethg++;

        // Switch ring backbone.
        SW_FR.ethg++ <--> TsnLink <--> SW_MR.ethg++;
        SW_MR.ethg++ <--> TsnLink <--> SW_RR.ethg++;
        SW_RR.ethg++ <--> TsnLink <--> SW_RL.ethg++;
        SW_RL.ethg++ <--> TsnLink <--> SW_ML.ethg++;
        SW_ML.ethg++ <--> TsnLink <--> SW_FL.ethg++;
        SW_FL.ethg++ <--> TsnLink <--> SW_FR.ethg++;

        // End-system access links.
        SW_FR.ethg++ <--> TsnLink <--> Camera_FR.ethg++;
        SW_FR.ethg++ <--> TsnLink <--> Sensor_FR_1.ethg++;
        SW_FR.ethg++ <--> TsnLink <--> Sensor_FR_2.ethg++;
        SW_MR.ethg++ <--> TsnLink <--> Camera_MR.ethg++;
        SW_RR.ethg++ <--> TsnLink <--> Sensor_RR_1.ethg++;
        SW_RR.ethg++ <--> TsnLink <--> Camera_RR.ethg++;

        SW_FL.ethg++ <--> TsnLink <--> Camera_FL.ethg++;
        SW_FL.ethg++ <--> TsnLink <--> Sensor_FL_1.ethg++;
        SW_FL.ethg++ <--> TsnLink <--> Sensor_FL_2.ethg++;
        SW_ML.ethg++ <--> TsnLink <--> Camera_ML.ethg++;
        SW_ML.ethg++ <--> TsnLink <--> Actuator_ML.ethg++;
        SW_RL.ethg++ <--> TsnLink <--> Sensor_RL_1.ethg++;
}
"""


VEHICLE_TSN_TOPOLOGY_FIGURE_NED = VEHICLE_TSN_REPLAY_NED.replace(
    "network VehicleTsnReplay",
    "network VehicleTsnTopologyFigure",
).replace(
    """        controller: CsvReplayController {
            @display("p=30,30;i=block/control,grey;is=vs");
        }

""",
    "",
)


CSV_REPLAY_CONTROLLER_H = """#ifndef __VEHICLETSNREPLAY_CSVREPLAYCONTROLLER_H
#define __VEHICLETSNREPLAY_CSVREPLAYCONTROLLER_H

#include <omnetpp.h>

#include <map>
#include <string>
#include <vector>

using namespace omnetpp;

class CsvReplayController : public cSimpleModule
{
  private:
    struct FlowInfo {
        int flowId = -1;
        std::string type;
        int src = -1;
        int dst = -1;
        long sizeBytes = 0;
        double periodUs = 0.0;
        double deadlineUs = 0.0;
        int priority = 0;
        std::string serviceType;
    };

    struct RouteHop {
        int flowId = -1;
        int hopIndex = -1;
        int src = -1;
        int dst = -1;
    };

    struct GclWindow {
        int flowId = -1;
        int src = -1;
        int dst = -1;
        double startUs = 0.0;
        double endUs = 0.0;
    };

    std::map<int, FlowInfo> flows;
    std::map<int, std::vector<RouteHop>> routes;
    std::vector<GclWindow> gclWindows;
    std::map<int, cModule *> nodeById;
    cMessage *startReplayMsg = nullptr;

  protected:
    void initialize() override;
    void handleMessage(cMessage *msg) override;
    void finish() override;

  private:
    std::string resolvePath(const char *path) const;
    void discoverNodes();
    void loadFlows(const std::string& path);
    void loadRoutes(const std::string& path);
    void loadGclSummary(const std::string& path);
    void registerReplayTables();
    void injectReplayPackets();
    static std::vector<std::string> splitCsvLine(const std::string& line);
};

#endif
"""


CSV_REPLAY_CONTROLLER_CC = """#include "CsvReplayController.h"
#include "TsnReplayNode.h"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>

Define_Module(CsvReplayController);

std::vector<std::string> CsvReplayController::splitCsvLine(const std::string& line)
{
    std::vector<std::string> cells;
    std::stringstream ss(line);
    std::string cell;
    while (std::getline(ss, cell, ',')) {
        cells.push_back(cell);
    }
    return cells;
}

std::string CsvReplayController::resolvePath(const char *path) const
{
    std::string value(path);
    if (value.empty()) {
        throw cRuntimeError("CSV path is empty");
    }

    // 绝对路径直接使用；相对路径按当前仿真工作目录解析。
    if (value.size() > 2 && value[1] == ':') {
        return value;
    }
    return value;
}

void CsvReplayController::initialize()
{
    TsnReplayNode::resetReplayState();
    discoverNodes();
    loadFlows(resolvePath(par("flowsFile").stringValue()));
    loadRoutes(resolvePath(par("routesFile").stringValue()));
    loadGclSummary(resolvePath(par("gclFile").stringValue()));
    registerReplayTables();

    startReplayMsg = new cMessage("start-real-packet-replay");
    scheduleAt(simTime(), startReplayMsg);
}

void CsvReplayController::discoverNodes()
{
    nodeById.clear();
    cModule *network = getParentModule();
    if (network == nullptr) {
        throw cRuntimeError("CsvReplayController has no parent network module");
    }

    for (cModule::SubmoduleIterator it(network); !it.end(); ++it) {
        cModule *submodule = *it;
        if (submodule != nullptr && submodule->hasPar("nodeId")) {
            nodeById[submodule->par("nodeId").intValue()] = submodule;
        }
    }

    if (par("verbose").boolValue()) {
        EV_INFO << "Discovered " << nodeById.size() << " replay nodes in OMNeT topology\\n";
    }
    recordScalar("discoveredReplayNodes", static_cast<double>(nodeById.size()));
}

void CsvReplayController::loadFlows(const std::string& path)
{
    std::ifstream input(path);
    if (!input.is_open()) {
        throw cRuntimeError("Cannot open flows.csv: %s", path.c_str());
    }

    std::string line;
    std::getline(input, line);  // header

    while (std::getline(input, line)) {
        if (line.empty()) {
            continue;
        }
        auto cells = splitCsvLine(line);
        if (cells.size() < 9) {
            throw cRuntimeError("Invalid flows.csv row: %s", line.c_str());
        }

        FlowInfo flow;
        flow.flowId = std::stoi(cells[0]);
        flow.type = cells[1];
        flow.src = std::stoi(cells[2]);
        flow.dst = std::stoi(cells[3]);
        flow.sizeBytes = std::stol(cells[4]);
        flow.periodUs = std::stod(cells[5]);
        flow.deadlineUs = std::stod(cells[6]);
        flow.priority = std::stoi(cells[7]);
        flow.serviceType = cells[8];
        flows[flow.flowId] = flow;
    }

    if (par("verbose").boolValue()) {
        EV_INFO << "Loaded " << flows.size() << " flows from " << path << "\\n";
    }
    recordScalar("loadedFlows", static_cast<double>(flows.size()));
}

void CsvReplayController::loadRoutes(const std::string& path)
{
    std::ifstream input(path);
    if (!input.is_open()) {
        throw cRuntimeError("Cannot open routes.csv: %s", path.c_str());
    }

    std::string line;
    std::getline(input, line);  // header

    int hopCount = 0;
    while (std::getline(input, line)) {
        if (line.empty()) {
            continue;
        }
        auto cells = splitCsvLine(line);
        if (cells.size() < 4) {
            throw cRuntimeError("Invalid routes.csv row: %s", line.c_str());
        }

        RouteHop hop;
        hop.flowId = std::stoi(cells[0]);
        hop.hopIndex = std::stoi(cells[1]);
        hop.src = std::stoi(cells[2]);
        hop.dst = std::stoi(cells[3]);
        routes[hop.flowId].push_back(hop);
        hopCount++;
    }

    for (auto& item : routes) {
        std::sort(item.second.begin(), item.second.end(), [](const RouteHop& a, const RouteHop& b) {
            return a.hopIndex < b.hopIndex;
        });
    }

    if (par("verbose").boolValue()) {
        EV_INFO << "Loaded " << hopCount << " route hops from " << path << "\\n";
    }
    recordScalar("loadedRouteHops", static_cast<double>(hopCount));
}

void CsvReplayController::loadGclSummary(const std::string& path)
{
    std::ifstream input(path);
    if (!input.is_open()) {
        throw cRuntimeError("Cannot open gcl.csv: %s", path.c_str());
    }

    std::string line;
    std::getline(input, line);  // header

    gclWindows.clear();
    int gclRows = 0;
    while (std::getline(input, line)) {
        if (line.empty()) {
            continue;
        }
        auto cells = splitCsvLine(line);
        if (cells.size() < 5) {
            throw cRuntimeError("Invalid gcl.csv row: %s", line.c_str());
        }

        GclWindow window;
        window.flowId = std::stoi(cells[0]);
        window.src = std::stoi(cells[1]);
        window.dst = std::stoi(cells[2]);
        window.startUs = std::stod(cells[3]);
        window.endUs = std::stod(cells[4]);
        gclWindows.push_back(window);
        gclRows++;
    }

    if (par("verbose").boolValue()) {
        EV_INFO << "Loaded " << gclRows << " GCL rows from " << path << "\\n";
    }
    recordScalar("loadedGclRows", static_cast<double>(gclRows));
}

void CsvReplayController::registerReplayTables()
{
    for (const auto& item : flows) {
        const FlowInfo& flow = item.second;
        TsnReplayNode::FlowMeta meta;
        meta.flowId = flow.flowId;
        meta.src = flow.src;
        meta.dst = flow.dst;
        meta.sizeBytes = flow.sizeBytes;
        meta.deadlineUs = flow.deadlineUs;
        TsnReplayNode::registerFlow(meta);
    }

    for (const auto& item : routes) {
        std::vector<TsnReplayNode::Hop> hops;
        for (const RouteHop& routeHop : item.second) {
            TsnReplayNode::Hop hop;
            hop.src = routeHop.src;
            hop.dst = routeHop.dst;
            hops.push_back(hop);
        }
        TsnReplayNode::registerRoute(item.first, hops);
    }

    for (const GclWindow& window : gclWindows) {
        TsnReplayNode::GclWindow nodeWindow;
        nodeWindow.flowId = window.flowId;
        nodeWindow.src = window.src;
        nodeWindow.dst = window.dst;
        nodeWindow.startUs = window.startUs;
        nodeWindow.endUs = window.endUs;
        TsnReplayNode::registerGclWindow(nodeWindow);
    }
}

void CsvReplayController::injectReplayPackets()
{
    int injected = 0;
    int missingSource = 0;

    for (const auto& item : flows) {
        const FlowInfo& flow = item.second;
        auto nodeIt = nodeById.find(flow.src);
        if (nodeIt == nodeById.end()) {
            EV_WARN << "Missing source node for flow=" << flow.flowId << " src=" << flow.src << "\\n";
            missingSource++;
            continue;
        }

        cModule *source = nodeIt->second;
        cGate *replayIn = source->gate("replayIn");
        if (replayIn == nullptr) {
            throw cRuntimeError("Source node %d has no replayIn gate", flow.src);
        }

        cPacket *packet = new cPacket(("flow-" + std::to_string(flow.flowId)).c_str());
        packet->setBitLength(flow.sizeBytes * 8);
        packet->addPar("flowId") = flow.flowId;
        packet->addPar("src") = flow.src;
        packet->addPar("dst") = flow.dst;
        packet->addPar("sizeBytes") = flow.sizeBytes;
        packet->addPar("deadlineUs") = flow.deadlineUs;
        packet->addPar("hopIndex") = 0;

        sendDirect(packet, replayIn);
        injected++;
    }

    if (par("verbose").boolValue()) {
        EV_INFO << "Injected " << injected << " real replay packets, missingSource="
                << missingSource << "\\n";
    }
    recordScalar("injectedReplayPackets", injected);
    recordScalar("missingSourcePackets", missingSource);
}

void CsvReplayController::handleMessage(cMessage *msg)
{
    if (msg == startReplayMsg) {
        startReplayMsg = nullptr;
        injectReplayPackets();
        delete msg;
        return;
    }

    delete msg;
}

void CsvReplayController::finish()
{
    if (startReplayMsg != nullptr) {
        cancelAndDelete(startReplayMsg);
        startReplayMsg = nullptr;
    }

    int scheduled = 0;
    int missingRoutes = 0;
    for (const auto& item : flows) {
        const FlowInfo& flow = item.second;
        if (routes.find(flow.flowId) == routes.end()) {
            missingRoutes++;
        }
        else {
            scheduled++;
        }
    }

    recordScalar("scheduledFlows", static_cast<double>(scheduled));
    recordScalar("missingRouteFlows", static_cast<double>(missingRoutes));
    recordScalar("realDeliveredFlows", TsnReplayNode::getDeliveredFlows());
    recordScalar("realDroppedPackets", TsnReplayNode::getDroppedFlows());
    recordScalar("realDeadlineOkFlows", TsnReplayNode::getDeadlineOkFlows());
    recordScalar("dropMissingRoute", TsnReplayNode::getMissingRouteDrops());
    recordScalar("dropInvalidHop", TsnReplayNode::getInvalidHopDrops());
    recordScalar("dropRouteMismatch", TsnReplayNode::getRouteMismatchDrops());
    recordScalar("dropNoGate", TsnReplayNode::getNoGateDrops());
    recordScalar("gclMatchedPackets", TsnReplayNode::getGclMatchedPackets());
    recordScalar("gclWaitedPackets", TsnReplayNode::getGclWaitedPackets());
    recordScalar("gclMissPackets", TsnReplayNode::getGclMissPackets());
    recordScalar("gclExpiredPackets", TsnReplayNode::getGclExpiredPackets());
    recordScalar("gclAvgWaitUs", TsnReplayNode::getGclAvgWaitUs());
    recordScalar("realAvgE2eDelayUs", TsnReplayNode::getAvgE2eDelayUs());
    recordScalar("realMaxE2eDelayUs", TsnReplayNode::getMaxE2eDelayUs());
}
"""


OMNETPP_INI = """[General]
network = vehicletsnreplay.VehicleTsnReplay
sim-time-limit = 250ms

# Store OMNeT results under the project-level results directory.
result-dir = ../results
output-scalar-file = ${resultdir}/VehicleTSNReplay-${datetimef}-${runnumber}.sca
output-vector-file = ${resultdir}/VehicleTSNReplay-${datetimef}-${runnumber}.vec

*.controller.flowsFile = "../input/flows.csv"
*.controller.routesFile = "../input/routes.csv"
*.controller.gclFile = "../input/gcl.csv"
*.controller.linkRateBps = 100000000
*.controller.verbose = true

[Config TopologyFigure]
description = "Topology-only network for paper figure export; no replay controller"
network = vehicletsnreplay.VehicleTsnTopologyFigure
sim-time-limit = 0s
"""


README = """# VehicleTSNReplay

This OMNeT++ project is the minimal replay bridge for the thesis TSN
experiments.

Current closed loop:

1. Python Chapter 3 exports `input/flows.csv`, `input/routes.csv`, `input/gcl.csv`.
2. `VehicleTsnReplay.ned` shows the 25-node in-vehicle topology.
3. `CsvReplayController` reads the CSV files and performs a first logical replay.
4. OMNeT++ records scalar/vector delay statistics under `results/`.

The first version intentionally does not yet implement the full INET TSN
queue/gate model.  It validates that OMNeT++ can load the same flows, routes,
GCL rows, and topology used by the Python experiment.  The next step is to
replace the logical replay with per-link forwarding and GCL gate checks.
"""


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(content)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    args = parser.parse_args()

    project = args.project
    if not project.exists():
        raise SystemExit(f"OMNeT project does not exist: {project}")

    input_dir = project / "input"
    required_inputs = [
        "flows.csv",
        "routes.csv",
        "gcl.csv",
        "topology_nodes.csv",
        "topology_edges.csv",
    ]
    missing = [name for name in required_inputs if not (input_dir / name).exists()]
    if missing:
        raise SystemExit(f"Missing exported input files: {missing}")

    write_text(project / "src" / "package.ned", PACKAGE_NED)
    write_text(project / "src" / "TsnReplayNode.ned", TSN_REPLAY_NODE_NED)
    write_text(project / "src" / "TsnReplayNode.h", TSN_REPLAY_NODE_H)
    write_text(project / "src" / "TsnReplayNode.cc", TSN_REPLAY_NODE_CC)
    write_text(project / "src" / "CsvReplayController.ned", CSV_REPLAY_CONTROLLER_NED)
    write_text(project / "src" / "VehicleTsnReplay.ned", VEHICLE_TSN_REPLAY_NED)
    write_text(project / "src" / "VehicleTsnTopologyFigure.ned", VEHICLE_TSN_TOPOLOGY_FIGURE_NED)
    write_text(project / "src" / "CsvReplayController.h", CSV_REPLAY_CONTROLLER_H)
    write_text(project / "src" / "CsvReplayController.cc", CSV_REPLAY_CONTROLLER_CC)
    write_text(project / "simulations" / "omnetpp.ini", OMNETPP_INI)
    write_text(project / "README.md", README)

    print(f"Scaffolded OMNeT replay project at: {project}")
    print("Generated:")
    for rel in [
        "src/package.ned",
        "src/TsnReplayNode.ned",
        "src/TsnReplayNode.h",
        "src/TsnReplayNode.cc",
        "src/CsvReplayController.ned",
        "src/VehicleTsnReplay.ned",
        "src/VehicleTsnTopologyFigure.ned",
        "src/CsvReplayController.h",
        "src/CsvReplayController.cc",
        "simulations/omnetpp.ini",
        "README.md",
    ]:
        print(f"  - {project / rel}")


if __name__ == "__main__":
    main()
