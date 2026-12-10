package org.cloudbus.cloudsim.algorithms;

import java.lang.reflect.Field;
import java.util.*;
import org.cloudbus.cloudsim.*;
import org.cloudbus.cloudsim.core.CloudSim;
import org.cloudbus.cloudsim.core.SimEntity;
import org.cloudbus.cloudsim.core.SimEvent;
import org.cloudbus.cloudsim.sdn.physicalcomponents.Link;
import org.cloudbus.cloudsim.sdn.physicalcomponents.PhysicalTopology;
import org.cloudbus.cloudsim.sdn.physicalcomponents.SDNDatacenter;
import org.cloudbus.cloudsim.sdn.physicalcomponents.SDNHost;
import org.cloudbus.cloudsim.sdn.physicalcomponents.Node;
import org.cloudbus.cloudsim.sdn.virtualcomponents.SDNVm;

public class NetworkLinkFaultScenario extends SimEntity {

    public static final int FAULT_STEP_EVENT = 999002;

    private final int sourceHostId;
    private final int targetNodeId;
    private final double faultStartTime;
    private final double faultEndTime;
    private final int faultSteps;
    private final double maxDegradation;
    private final double maxLatencyIncrease;
    private final double noiseLevel;
    private int currentStep;

    private Link targetLink;
    private double originalUpBw = -1;
    private double originalDownBw = -1;
    private double originalLatency = -1;

    public interface FaultStepCallback {
        void onFaultStep(int sourceHostId, int targetNodeId, double degradationFactor, double currentTime);
    }
    private final FaultStepCallback callback;

    public NetworkLinkFaultScenario(
            String name,
            int sourceHostId,
            int targetNodeId,
            double faultStartTime,
            double faultEndTime,
            int faultSteps,
            double maxDegradation,
            double maxLatencyIncrease,
            double noiseLevel,
            FaultStepCallback callback) {
        super(name);
        this.sourceHostId = sourceHostId;
        this.targetNodeId = targetNodeId;
        this.faultStartTime = faultStartTime;
        this.faultEndTime = faultEndTime;
        this.faultSteps = faultSteps;
        this.maxDegradation = maxDegradation;
        this.maxLatencyIncrease = maxLatencyIncrease;
        this.noiseLevel = noiseLevel;
        this.callback = callback;
        this.currentStep = 0;
    }

    public NetworkLinkFaultScenario(
            String name,
            int sourceHostId,
            int targetNodeId,
            double faultStartTime,
            double faultEndTime,
            int faultSteps,
            double maxDegradation,
            double maxLatencyIncrease) {
        this(name, sourceHostId, targetNodeId, faultStartTime, faultEndTime,
             faultSteps, maxDegradation, maxLatencyIncrease, 0.0, null);
    }

    @Override
    public void startEntity() {
        CloudSim.send(getId(), getId(), faultStartTime, FAULT_STEP_EVENT, null);
    }

    @Override
    public void processEvent(SimEvent ev) {
        if (ev.getTag() != FAULT_STEP_EVENT) {
            return;
        }

        applyFaultStep();
        currentStep++;

        if (currentStep < faultSteps) {
            double nextTime = faultStartTime
                    + (faultEndTime - faultStartTime) * currentStep / (faultSteps - 1);
            CloudSim.send(getId(), getId(), nextTime - CloudSim.clock(), FAULT_STEP_EVENT, null);
        } else {
            restoreLink();
            Log.printLine(getName()
                    + ": Network link fault injection completed at t=" + CloudSim.clock());
        }
    }

    private SDNHost findHostById(int hostId) {
        List<Integer> dcIds = CloudSim.getCloudResourceList();
        if (dcIds == null) return null;

        for (Integer dcId : dcIds) {
            SDNDatacenter dc = (SDNDatacenter) CloudSim.getEntity(dcId);
            if (dc == null) continue;

            for (Host host : dc.getHostList()) {
                if (host.getId() == hostId) {
                    return (SDNHost) host;
                }
            }
        }
        return null;
    }

    private Node findNodeById(int nodeId) {
        List<Integer> dcIds = CloudSim.getCloudResourceList();
        if (dcIds == null) return null;

        for (Integer dcId : dcIds) {
            SDNDatacenter dc = (SDNDatacenter) CloudSim.getEntity(dcId);
            if (dc == null) continue;

            Node node = dc.getNOS().getPhysicalTopology().getNode(nodeId);
            if (node != null) {
                return node;
            }
        }
        return null;
    }

    private Link findLinkBetween(SDNHost host, Node targetNode) {
        if (host == null || targetNode == null) return null;

        Link direct = host.getLinkTo(targetNode);
        if (direct != null) {
            return direct;
        }

        List<Integer> dcIds = CloudSim.getCloudResourceList();
        if (dcIds == null) return null;

        for (Integer dcId : dcIds) {
            SDNDatacenter dc = (SDNDatacenter) CloudSim.getEntity(dcId);
            if (dc == null) continue;

            PhysicalTopology topology = dc.getNOS().getPhysicalTopology();
            for (Link link : topology.getAdjacentLinks(host)) {
                Node other = link.getOtherNode(host);
                if (other != null && other.getAddress() == targetNode.getAddress()) {
                    return link;
                }
            }
        }
        return null;
    }

    private void applyFaultStep() {
        SDNHost sourceHost = findHostById(sourceHostId);
        Node targetNode = findNodeById(targetNodeId);

        if (sourceHost == null || targetNode == null) {
            Log.printLine(getName() + ": Host id=" + sourceHostId + " or Node id=" + targetNodeId + " NOT found!");
            return;
        }

        targetLink = findLinkBetween(sourceHost, targetNode);
        if (targetLink == null) {
            Log.printLine(getName() + ": Link between host " + sourceHostId + " and node " + targetNodeId + " NOT found!");
            return;
        }

        if (currentStep == 0) {
            originalUpBw = targetLink.getBw(sourceHost);
            originalDownBw = targetLink.getBw(targetNode);
            originalLatency = targetLink.getLatency();
            Log.printLine(String.format(
                "%.2f: %s | TARGET LINK: Host%d <-> Node%d | Original BW=%.0f, Latency=%.2fms",
                CloudSim.clock(), getName(), sourceHostId, targetNodeId,
                originalUpBw, originalLatency));

            /* Ghi sự kiện lỗi cho các VM trên host nguồn (chỉ VM thuộc
             * SCALE_OUT_VNF_NAMES để khớp với sự kiện phục hồi scale-out) */
            for (Vm vm : sourceHost.getVmList()) {
                if (!(vm instanceof SDNVm)) continue;
                SDNVm sdnVm = (SDNVm) vm;
                String vmName = sdnVm.getName();
                if (vmName == null || !actions.SCALE_OUT_VNF_NAMES.contains(vmName)) continue;
                XGBoostOverloadClassifier.logFaultEvent(vmName, vm.getId(), "LINK",
                        String.format("link fault start, host=%d, node=%d, maxDegradation=%.2f",
                                sourceHostId, targetNodeId, maxDegradation));
            }
        }

        double progress = (double) currentStep / Math.max(1, faultSteps - 1);
        double bwDegradationFactor = 1.0 - progress * maxDegradation;
        double latencyIncrease = progress * maxLatencyIncrease;

        if (noiseLevel > 0) {
            double noise = (Math.random() - 0.5) * 2 * noiseLevel;
            bwDegradationFactor = Math.max(0.05, Math.min(1.0, bwDegradationFactor + noise));
        }

        Log.printLine(String.format(
            "%.2f: %s | STEP %d/%d | BW Degradation=%.1f%% (link_cap=%.1f%%), Latency=%.2fms (+%.2fms)",
            CloudSim.clock(), getName(),
            currentStep + 1, faultSteps,
            (1.0 - bwDegradationFactor) * 100,
            bwDegradationFactor * 100,
            originalLatency + latencyIncrease, latencyIncrease));

        degradeLinkBandwidth(bwDegradationFactor);
        increaseLinkLatency(originalLatency + latencyIncrease);

        if (callback != null) {
            callback.onFaultStep(sourceHostId, targetNodeId, bwDegradationFactor, CloudSim.clock());
        }

        logLinkState();
    }

    private void degradeLinkBandwidth(double bwFactor) {
        try {
            Field upBwField = Link.class.getDeclaredField("upBW");
            upBwField.setAccessible(true);
            upBwField.setDouble(targetLink, originalUpBw * bwFactor);

            Field downBwField = Link.class.getDeclaredField("downBW");
            downBwField.setAccessible(true);
            downBwField.setDouble(targetLink, originalDownBw * bwFactor);

            Log.printLine(String.format(
                "  Link BW degraded: up %.0f->%.0f, down %.0f->%.0f",
                originalUpBw, originalUpBw * bwFactor,
                originalDownBw, originalDownBw * bwFactor));
        } catch (Exception e) {
            Log.printLine(getName() + ": Error degrading link BW: " + e.getMessage());
        }
    }

    private void increaseLinkLatency(double newLatency) {
        try {
            Field latencyField = Link.class.getDeclaredField("latency");
            latencyField.setAccessible(true);
            latencyField.setDouble(targetLink, newLatency);

            Log.printLine(String.format(
                "  Link latency increased: %.2f->%.2f ms",
                originalLatency, newLatency));
        } catch (Exception e) {
            Log.printLine(getName() + ": Error increasing link latency: " + e.getMessage());
        }
    }

    private void logLinkState() {
        if (targetLink == null) return;

        Log.printLine(String.format(
            "  LinkState: bw=%.0f, latency=%.2fms",
            targetLink.getBw(), targetLink.getLatency()));

        SDNHost sourceHost = findHostById(sourceHostId);
        if (sourceHost != null) {
            for (Vm vm : sourceHost.getVmList()) {
                if (vm instanceof SDNVm) {
                    SDNVm sdnVm = (SDNVm) vm;
                    Log.printLine(String.format(
                        "    VM %s: allocatedMips=%.0f, allocatedBw=%d",
                        sdnVm.getName(), sdnVm.getMips(), sdnVm.getCurrentAllocatedBw()));
                }
            }
        }
    }

    private void restoreLink() {
        if (targetLink == null || originalUpBw < 0) return;
        try {
            Field upBwField = Link.class.getDeclaredField("upBW");
            upBwField.setAccessible(true);
            upBwField.setDouble(targetLink, originalUpBw);

            Field downBwField = Link.class.getDeclaredField("downBW");
            downBwField.setAccessible(true);
            downBwField.setDouble(targetLink, originalDownBw);

            Field latencyField = Link.class.getDeclaredField("latency");
            latencyField.setAccessible(true);
            latencyField.setDouble(targetLink, originalLatency);

            Log.printLine(String.format(
                "%.2f: %s | RESTORED LINK: %s | BW=%.0f/%.0f, Latency=%.2fms",
                CloudSim.clock(), getName(), targetLink, originalUpBw, originalDownBw, originalLatency));
        } catch (Exception e) {
            Log.printLine(getName() + ": Error restoring link: " + e.getMessage());
        }
    }

    @Override
    public void shutdownEntity() {
        Log.printLine(CloudSim.clock() + ": " + getName() + " shutting down.");
    }
}
