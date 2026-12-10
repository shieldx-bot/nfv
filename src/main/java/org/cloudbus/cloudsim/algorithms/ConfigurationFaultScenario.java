package org.cloudbus.cloudsim.algorithms;

import java.util.*;
import org.cloudbus.cloudsim.*;
import org.cloudbus.cloudsim.core.CloudSim;
import org.cloudbus.cloudsim.core.SimEntity;
import org.cloudbus.cloudsim.core.SimEvent;
import org.cloudbus.cloudsim.sdn.nos.NetworkOperatingSystem;
import org.cloudbus.cloudsim.sdn.physicalcomponents.SDNDatacenter;
import org.cloudbus.cloudsim.sdn.physicalcomponents.SDNHost;
import org.cloudbus.cloudsim.sdn.virtualcomponents.SDNVm;

/**
 * Tiêm kịch bản lỗi cấu hình VNF (sai IP, cổng, tham số kết nối)
 * trong khoảng cloudsim.clock() 20 -> 30.
 *
 * Lỗi không xảy ra đột ngột: mỗi bước tăng severity,
 * tạo ra hiện tượng dần dần ảnh hưởng đến MIPS và BW của VM
 * thông qua overhead retry/retransmission.
 *
 * Sau mỗi bước, có thể kích hoạt cơ chế phản ứng
 * thông qua XGBoostOverloadClassifier.reactToConfigurationFault().
 */
public class ConfigurationFaultScenario extends SimEntity {

    public static final int FAULT_STEP_EVENT = 999003;

    private final int targetVmId;
    private final double faultStartTime;
    private final double faultEndTime;
    private final int faultSteps;
    private final double maxSeverity;
    private final double noiseLevel;
    private int currentStep;

    public interface FaultStepCallback {
        void onFaultStep(int vmId, double faultSeverity, double currentTime);
    }
    private final FaultStepCallback callback;

    private static final Map<Integer, Double> faultSeverityMap = new HashMap<>();
    private static final Set<Integer> isolatedVmIds = new HashSet<>();

    public static boolean isIsolated(int vmId) { return isolatedVmIds.contains(vmId); }
    public static void markIsolated(int vmId) { isolatedVmIds.add(vmId); faultSeverityMap.remove(vmId); }

    public static double getFaultSeverity(int vmId) {
        return faultSeverityMap.getOrDefault(vmId, 0.0);
    }

    public ConfigurationFaultScenario(
            String name,
            int targetVmId,
            double faultStartTime,
            double faultEndTime,
            int faultSteps,
            double maxSeverity,
            double noiseLevel,
            FaultStepCallback callback) {
        super(name);
        this.targetVmId = targetVmId;
        this.faultStartTime = faultStartTime;
        this.faultEndTime = faultEndTime;
        this.faultSteps = faultSteps;
        this.maxSeverity = maxSeverity;
        this.noiseLevel = noiseLevel;
        this.callback = callback;
        this.currentStep = 0;
    }

    public ConfigurationFaultScenario(
            String name,
            int targetVmId,
            double faultStartTime,
            double faultEndTime,
            int faultSteps,
            double maxSeverity) {
        this(name, targetVmId, faultStartTime, faultEndTime,
             faultSteps, maxSeverity, 0.0, null);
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

        if (isIsolated(targetVmId)) {
            Log.printLine(getName()
                    + ": VM id=" + targetVmId + " is isolated, stopping fault injection.");
            return;
        }

        applyFaultStep();
        currentStep++;

        if (currentStep < faultSteps) {
            double nextTime = faultStartTime
                    + (faultEndTime - faultStartTime) * currentStep / (faultSteps - 1);
            CloudSim.send(
                getId(), getId(),
                nextTime - CloudSim.clock(),
                FAULT_STEP_EVENT,
                null
            );
        } else {
            faultSeverityMap.remove(targetVmId);
            isolatedVmIds.remove(targetVmId);
            Log.printLine(getName()
                    + ": Configuration fault injection completed at t=" + CloudSim.clock());
        }
    }

    private SDNVm findTargetVm() {
        Vm vm = NetworkOperatingSystem.findVmGlobal(targetVmId);
        if (vm instanceof SDNVm) {
            return (SDNVm) vm;
        }
        return null;
    }

    private void applyFaultStep() {
        if (isIsolated(targetVmId)) {
            Log.printLine(getName() + ": VM id=" + targetVmId + " is isolated, skipping fault step.");
            return;
        }

        SDNVm sdnVm = findTargetVm();
        if (sdnVm == null) {
            Log.printLine(getName() + ": VM id=" + targetVmId + " NOT found!");
            return;
        }

        double progress = (double) currentStep / Math.max(1, faultSteps - 1);
        double faultSeverity = progress * maxSeverity;

        if (noiseLevel > 0) {
            double noise = (Math.random() - 0.5) * 2 * noiseLevel;
            faultSeverity = Math.max(0.0, Math.min(maxSeverity, faultSeverity + noise));
        }

        faultSeverityMap.put(targetVmId, faultSeverity);

        Log.printLine(String.format(
            "%.2f: %s | STEP %d/%d | Fault severity=%.2f (%.0f%% misconfigured)",
            CloudSim.clock(), getName(),
            currentStep + 1, faultSteps,
            faultSeverity, faultSeverity * 100));

        if (currentStep == 0) {
            XGBoostOverloadClassifier.logFaultEvent(sdnVm.getName(), targetVmId, "CONFIG",
                    String.format("config fault start, maxSeverity=%.2f", maxSeverity));
        }

        injectMetricsOverhead(sdnVm, faultSeverity);

        if (callback != null) {
            callback.onFaultStep(targetVmId, faultSeverity, CloudSim.clock());
        }

        logVmState(sdnVm);
    }

    private void injectMetricsOverhead(SDNVm vm, double severity) {
        if (isIsolated(vm.getId())) {
            Log.printLine(String.format(
                "%.2f: %s | VM %s (id=%d) is isolated, skipping metrics overhead injection",
                CloudSim.clock(), getName(), vm.getName(), vm.getId()));
            return;
        }

        String vmName = vm.getName();
        if (vmName == null || vmName.isEmpty()) {
            vmName = "vm" + vm.getId();
        }

        double cpuOverhead = 0.05 + severity * 0.20;
        double bwOverhead = 0.05 + severity * 0.30;

        List<Double> mipsList = input_metrix_prediction_vm.list_mips_vm
            .computeIfAbsent(vmName, k -> new ArrayList<>());
        List<Double> bwList = input_metrix_prediction_vm.list_bw_vm
            .computeIfAbsent(vmName, k -> new ArrayList<>());

        double lastCpu = mipsList.isEmpty() ? 0.0 : mipsList.get(mipsList.size() - 1);
        double lastBw = bwList.isEmpty() ? 0.0 : bwList.get(bwList.size() - 1);

        double inflatedCpu = Math.min(1.0, lastCpu + cpuOverhead);
        double inflatedBw = Math.min(1.0, lastBw + bwOverhead);

        mipsList.add(inflatedCpu);
        bwList.add(inflatedBw);
    }

    private void logVmState(SDNVm vm) {
        String vmName = vm.getName();
        if (vmName == null || vmName.isEmpty()) {
            vmName = "vm" + vm.getId();
        }
        List<Double> mipsList = input_metrix_prediction_vm.list_mips_vm.get(vmName);
        List<Double> bwList = input_metrix_prediction_vm.list_bw_vm.get(vmName);
        double lastCpu = (mipsList != null && !mipsList.isEmpty()) ? mipsList.get(mipsList.size() - 1) : 0.0;
        double lastBw = (bwList != null && !bwList.isEmpty()) ? bwList.get(bwList.size() - 1) : 0.0;
        Log.printLine(String.format(
            "  VMState: %s cpu=%.2f, bw=%.2f",
            vmName, lastCpu, lastBw));
    }

    @Override
    public void shutdownEntity() {
        Log.printLine(CloudSim.clock() + ": " + getName() + " shutting down.");
        faultSeverityMap.remove(targetVmId);
        isolatedVmIds.remove(targetVmId);
    }
}
