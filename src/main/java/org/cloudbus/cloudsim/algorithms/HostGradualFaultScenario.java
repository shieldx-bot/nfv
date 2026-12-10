package org.cloudbus.cloudsim.algorithms;

import java.lang.reflect.Field;
import java.util.*;
import org.cloudbus.cloudsim.*;
import org.cloudbus.cloudsim.core.CloudSim;
import org.cloudbus.cloudsim.core.SimEntity;
import org.cloudbus.cloudsim.core.SimEvent;
import org.cloudbus.cloudsim.provisioners.BwProvisioner;
import org.cloudbus.cloudsim.sdn.physicalcomponents.SDNDatacenter;
import org.cloudbus.cloudsim.sdn.physicalcomponents.SDNHost;
import org.cloudbus.cloudsim.sdn.virtualcomponents.SDNVm;

/**
 * Tiêm kịch bản lỗi phần cứng host vật lý với sự suy giảm dần
 * trong khoảng cloudsim.clock() 20 -> 30.
 *
 * Lỗi không xảy ra đột ngột: mỗi bước suy giảm cả MIPS và BW,
 * sau đó tái phân bổ lại cho các VM đang chạy, tạo ra hiện tượng
 * dần dần ảnh hưởng đến hiệu năng VM.
 *
 * Sau mỗi bước suy giảm, có thể kích hoạt cơ chế phản ứng
 * thông qua XGBoostOverloadClassifier.reactToHostFault().
 */
public class HostGradualFaultScenario extends SimEntity {

    /** Tag sự kiện bước suy giảm nội bộ */
    public static final int FAULT_STEP_EVENT = 999001;

    private final int targetHostId;
    private final double faultStartTime;
    private final double faultEndTime;
    private final int faultSteps;
    private final double maxDegradation; // 0.0 - 1.0
    private final double noiseLevel;     // 0.0 = không nhiễu
    private int currentStep;

    /* Lưu giá trị gốc để tính tỷ lệ suy giảm */
    private double originalTotalMips = -1;
    private long   originalBw       = -1;
    private double originalPeMips    = -1;

    /** Callback để thông báo sau mỗi bước suy giảm (có thể null). */
    public interface FaultStepCallback {
        void onFaultStep(int hostId, double degradationFactor, double currentTime);
    }
    private final FaultStepCallback callback;

    /**
     * @param name             Tên entity CloudSim
     * @param targetHostId     ID host cần đặt lỗi
     * @param faultStartTime   Thời điểm bắt đầu suy giảm (cloudsim.clock)
     * @param faultEndTime     Thời điểm kết thúc suy giảm
     * @param faultSteps       Số bước suy giảm đều trong khoảng 20->30
     * @param maxDegradation   Tỷ lệ suy giảm tối đa (0.75 = còn 25% capacity)
     * @param noiseLevel       Mức nhiễu ngẫu nhiên (0.0 = không nhiễu, 0.1 = ±10%)
     * @param callback         Callback sau mỗi bước (có thể null)
     */
    public HostGradualFaultScenario(
            String name,
            int targetHostId,
            double faultStartTime,
            double faultEndTime,
            int faultSteps,
            double maxDegradation,
            double noiseLevel,
            FaultStepCallback callback) {
        super(name);
        this.targetHostId   = targetHostId;
        this.faultStartTime = faultStartTime;
        this.faultEndTime   = faultEndTime;
        this.faultSteps     = faultSteps;
        this.maxDegradation = maxDegradation;
        this.noiseLevel     = noiseLevel;
        this.callback       = callback;
        this.currentStep    = 0;
    }

    public HostGradualFaultScenario(
            String name,
            int targetHostId,
            double faultStartTime,
            double faultEndTime,
            int faultSteps,
            double maxDegradation) {
        this(name, targetHostId, faultStartTime, faultEndTime,
             faultSteps, maxDegradation, 0.0, null);
    }

    @Override
    public void startEntity() {
        // Lên lịch bước suy giảm đầu tiên tại faultStartTime
        CloudSim.send(
            getId(), getId(),
            faultStartTime,
            FAULT_STEP_EVENT,
            null
        );
    }

    @Override
    public void processEvent(SimEvent ev) {
        if (ev.getTag() != FAULT_STEP_EVENT) {
            return;
        }

        applyFaultStep();
        currentStep++;

        if (currentStep < faultSteps) {
            // Lên lịch bước tiếp theo (khoảng cách đều giữa các bước)
            double nextTime = faultStartTime
                    + (faultEndTime - faultStartTime) * currentStep / (faultSteps - 1);
            CloudSim.send(
                getId(), getId(),
                nextTime - CloudSim.clock(),
                FAULT_STEP_EVENT,
                null
            );
        } else {
            SDNHost host = findTargetHost();
            if (host != null) {
                restoreHost(host);
            }
            Log.printLine(getName()
                    + ": Fault injection completed at t=" + CloudSim.clock());
        }
    }

    private SDNHost findTargetHost() {
        List<Integer> dcIds = CloudSim.getCloudResourceList();
        if (dcIds == null) return null;

        for (Integer dcId : dcIds) {
            SDNDatacenter dc = (SDNDatacenter) CloudSim.getEntity(dcId);
            if (dc == null) continue;

            for (Host host : dc.getHostList()) {
                if (host.getId() == targetHostId) {
                    return (SDNHost) host;
                }
            }
        }
        return null;
    }

    private void applyFaultStep() {
        SDNHost host = findTargetHost();
        if (host == null) {
            Log.printLine(getName() + ": Host id=" + targetHostId + " NOT found!");
            return;
        }

        /* Bước 0: khởi tạo giá trị gốc */
        if (currentStep == 0) {
            originalTotalMips = host.getTotalMips();
            originalBw        = host.getBw();
            if (!host.getPeList().isEmpty()) {
                originalPeMips = host.getPeList().get(0).getPeProvisioner().getMips();
            }
            Log.printLine(String.format(
                "%.2f: %s | TARGET HOST: %s (id=%d) | Original MIPS=%.0f, BW=%d",
                CloudSim.clock(), getName(), host.getName(), host.getId(),
                originalTotalMips, originalBw));

            /* Ghi sự kiện lỗi cho từng VM chịu ảnh hưởng (chỉ VM thuộc
             * SCALE_OUT_VNF_NAMES vì cơ chế phục hồi scale-out chỉ tác động
             * lên các VM này — giúp calculate_mttr.py ghép cặp fault -> recovery) */
            for (Vm vm : host.getVmList()) {
                if (!(vm instanceof SDNVm)) continue;
                SDNVm sdnVm = (SDNVm) vm;
                String vmName = sdnVm.getName();
                if (vmName == null || !actions.SCALE_OUT_VNF_NAMES.contains(vmName)) continue;
                XGBoostOverloadClassifier.logFaultEvent(vmName, vm.getId(), "HOST",
                        String.format("host degradation start, host=%s, maxDegradation=%.2f",
                                host.getName(), maxDegradation));
            }
        }

        double progress = (double) currentStep / Math.max(1, faultSteps - 1);
        double degradationFactor = 1.0 - progress * maxDegradation;

        /* Thêm nhiễu nếu cần */
        if (noiseLevel > 0) {
            double noise = (Math.random() - 0.5) * 2 * noiseLevel;
            degradationFactor = Math.max(0.1, Math.min(1.0, degradationFactor + noise));
        }

        Log.printLine(String.format(
            "%.2f: %s | STEP %d/%d | Degradation=%.1f%% (capacity=%.1f%%)",
            CloudSim.clock(), getName(),
            currentStep + 1, faultSteps,
            (1.0 - degradationFactor) * 100,
            degradationFactor * 100));

        /* 1. Suy giảm MIPS trên từng PE */
        degradeMips(host, degradationFactor);

        /* 2. Suy giảm BW và tái phân bổ cho các VM */
        degradeBandwidth(host, degradationFactor);

        /* 3. Gọi callback (nếu có) để kích hoạt cơ chế phản ứng */
        if (callback != null) {
            callback.onFaultStep(host.getId(), degradationFactor, CloudSim.clock());
        }

        /* 4. In trạng thái host + VM */
        logHostState(host);
    }

    private void degradeMips(SDNHost host, double degradationFactor) {
        double newPeMips = originalPeMips * degradationFactor;
        for (Pe pe : host.getPeList()) {
            pe.setMips(newPeMips);
        }

        VmScheduler scheduler = host.getVmScheduler();

        if (host.getVmList().isEmpty()) {
            scheduler.deallocatePesForAllVms();
            return;
        }

        /* Lưu allocation hiện tại để fallback nếu cần */
        Map<Vm, List<Double>> currentAllocations = new HashMap<>();
        for (Vm vm : host.getVmList()) {
            List<Double> mips = scheduler.getAllocatedMipsForVm(vm);
            if (mips != null) {
                currentAllocations.put(vm, new ArrayList<>(mips));
            }
        }

        /* Xóa toàn bộ allocation cũ */
        scheduler.deallocatePesForAllVms();

        /* Tính tổng MIPS yêu cầu của tất cả VM */
        double totalRequestedMips = 0.0;
        Map<Vm, List<Double>> vmRequestedMap = new LinkedHashMap<>();
        for (Vm vm : host.getVmList()) {
            List<Double> requested = vm.getCurrentRequestedMips();
            if (requested == null || requested.isEmpty()) {
                requested = currentAllocations.get(vm);
            }
            if (requested == null || requested.isEmpty()) {
                requested = Collections.singletonList(vm.getMips());
            }
            vmRequestedMap.put(vm, requested);
            for (Double m : requested) {
                totalRequestedMips += m;
            }
        }

        double totalHostMips = host.getTotalMips(); // total host capacity after degradation

        /* Tỷ lệ chia sẻ MIPS để đảm bảo tổng MIPS phân bổ không vượt quá host capacity */
        double mipsScaleRatio = degradationFactor;
        if (totalRequestedMips > 0 && (totalRequestedMips * degradationFactor) > totalHostMips) {
            mipsScaleRatio = (totalHostMips / totalRequestedMips) * 0.9999;
        }

        /* Tái phân bổ MIPS theo tỷ lệ suy giảm */
        for (Vm vm : host.getVmList()) {
            List<Double> requested = vmRequestedMap.get(vm);
            if (requested == null) continue;

            List<Double> scaled = new ArrayList<>();
            for (Double m : requested) {
                double targetMips = m * mipsScaleRatio;
                targetMips = Math.min(newPeMips, targetMips);
                double avail = scheduler.getAvailableMips();
                if (avail > 0 && targetMips > avail) {
                    targetMips = Math.min(newPeMips, avail);
                }
                scaled.add(Math.max(0.0, targetMips));
            }

            boolean ok = scheduler.allocatePesForVm(vm, scaled);
            if (!ok) {
                double remainingAvail = Math.max(0.0, Math.min(newPeMips, scheduler.getAvailableMips()));
                List<Double> fallback = new ArrayList<>();
                for (int p = 0; p < vm.getNumberOfPes(); p++) {
                    fallback.add(remainingAvail / vm.getNumberOfPes());
                }
                boolean fallbackOk = scheduler.allocatePesForVm(vm, fallback);
                if (!fallbackOk) {
                    List<Double> zeroList = new ArrayList<>();
                    for (int p = 0; p < vm.getNumberOfPes(); p++) {
                        zeroList.add(0.0);
                    }
                    scheduler.allocatePesForVm(vm, zeroList);
                }
                Log.printLine(String.format(
                    "  WARNING: Adjusted MIPS for VM %s at degradation=%.2f (allocated=%s)",
                    vm, degradationFactor, scheduler.getAllocatedMipsForVm(vm)));
            }
        }
    }

    private void restoreHost(SDNHost host) {
        if (originalPeMips <= 0 || originalBw <= 0) return;

        // Khôi phục MIPS trên từng PE
        for (Pe pe : host.getPeList()) {
            pe.setMips(originalPeMips);
        }

        // Khôi phục BW
        try {
            BwProvisioner bwProv = host.getBwProvisioner();
            Field bwField = BwProvisioner.class.getDeclaredField("bw");
            bwField.setAccessible(true);
            bwField.setLong(bwProv, originalBw);

            Field availBwField = BwProvisioner.class.getDeclaredField("availableBw");
            availBwField.setAccessible(true);
            availBwField.setLong(bwProv, originalBw);
        } catch (Exception e) {
            Log.printLine(getName() + ": Error restoring BW: " + e.getMessage());
        }

        // Tái phân bổ MIPS đầy đủ cho các VM hiện tại
        VmScheduler scheduler = host.getVmScheduler();
        scheduler.deallocatePesForAllVms();
        for (Vm vm : host.getVmList()) {
            List<Double> requested = vm.getCurrentRequestedMips();
            if (requested == null || requested.isEmpty()) {
                requested = Collections.singletonList(vm.getMips());
            }
            List<Double> target = new ArrayList<>();
            for (Double m : requested) {
                target.add(Math.min(originalPeMips, Math.max(0.0, Math.min(m, scheduler.getAvailableMips()))));
            }
            scheduler.allocatePesForVm(vm, target);
        }

        // Tái phân bổ BW đầy đủ cho các VM hiện tại
        BwProvisioner bwProv = host.getBwProvisioner();
        bwProv.deallocateBwForAllVms();
        for (Vm vm : host.getVmList()) {
            long reqBw = vm.getCurrentRequestedBw();
            long availBw = bwProv.getAvailableBw();
            bwProv.allocateBwForVm(vm, Math.min(reqBw, availBw));
        }

        Log.printLine(String.format(
            "%.2f: %s | RESTORED HOST: %s (id=%d) | MIPS=%d, BW=%d",
            CloudSim.clock(), getName(), host.getName(), host.getId(),
            host.getTotalMips(), host.getBw()));
    }

    private void degradeBandwidth(SDNHost host, double degradationFactor) {
        BwProvisioner bwProv = host.getBwProvisioner();
        long newBw = (long) (originalBw * degradationFactor);

        /* Lưu BW allocation hiện tại của từng VM */
        Map<Vm, Long> originalAllocations = new HashMap<>();
        for (Vm vm : host.getVmList()) {
            originalAllocations.put(vm, vm.getCurrentAllocatedBw());
        }

        /* Dùng reflection để giảm capacity của BwProvisioner */
        try {
            Field bwField = BwProvisioner.class.getDeclaredField("bw");
            bwField.setAccessible(true);
            bwField.setLong(bwProv, newBw);

            Field availBwField = BwProvisioner.class.getDeclaredField("availableBw");
            availBwField.setAccessible(true);
            availBwField.setLong(bwProv, newBw);
        } catch (Exception e) {
            Log.printLine(getName() + ": Error degrading BW: " + e.getMessage());
            return;
        }

        /* Xóa bảng allocation cũ */
        bwProv.deallocateBwForAllVms();

        /* Tái phân bổ BW theo tỷ lệ suy giảm */
        long totalOriginalBw = 0;
        for (long bw : originalAllocations.values()) {
            totalOriginalBw += bw;
        }

        if (totalOriginalBw > 0) {
            double bwScaleFactor = (double) newBw / totalOriginalBw;
            for (Vm vm : host.getVmList()) {
                long newAllocated = (long) (originalAllocations.get(vm) * bwScaleFactor);
                bwProv.allocateBwForVm(vm, newAllocated);
            }
        }

        Log.printLine(String.format(
            "  BW degraded: %d -> %d (%.1f%%)",
            originalBw, newBw, degradationFactor * 100));
    }

    private void logHostState(SDNHost host) {
        double totalMips  = host.getTotalMips();
        double availableM = host.getAvailableMips();
        long   bw         = host.getBw();
        int    vmCount    = host.getVmList().size();

        Log.printLine(String.format(
            "  HostState: totalMips=%.0f, availableMips=%.0f, bw=%d, vms=%d",
            totalMips, availableM, bw, vmCount));

        for (Vm vm : host.getVmList()) {
            List<Double> alloc = host.getAllocatedMipsForVm(vm);
            double totalAlloc = 0;
            if (alloc != null) {
                for (Double m : alloc) totalAlloc += m;
            }
            Log.printLine(String.format(
                "    VM %s: allocatedMips=%.0f, allocatedBw=%d",
                vm, totalAlloc, vm.getCurrentAllocatedBw()));
        }
    }

    @Override
    public void shutdownEntity() {
        Log.printLine(CloudSim.clock() + ": " + getName() + " shutting down.");
    }
}
