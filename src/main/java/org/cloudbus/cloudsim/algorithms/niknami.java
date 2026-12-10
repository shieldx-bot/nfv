package org.cloudbus.cloudsim.algorithms;

import java.lang.reflect.Field;
import java.util.*;
import org.cloudbus.cloudsim.Log;
import org.cloudbus.cloudsim.core.CloudSim;
import org.cloudbus.cloudsim.Host;
import org.cloudbus.cloudsim.CloudletScheduler;
import org.cloudbus.cloudsim.algorithms.getHop_Latenct_full_hosy.HostMetrics;
import org.cloudbus.cloudsim.sdn.Configuration;
import org.cloudbus.cloudsim.sdn.CloudletSchedulerSpaceSharedMonitor;
import org.cloudbus.cloudsim.sdn.physicalcomponents.SDNDatacenter;
import org.cloudbus.cloudsim.sdn.physicalcomponents.SDNHost;
import org.cloudbus.cloudsim.sdn.nos.NetworkOperatingSystem;
import org.cloudbus.cloudsim.sdn.sfc.ServiceFunction;
import org.cloudbus.cloudsim.sdn.sfc.ServiceFunctionAutoScaler;
import org.cloudbus.cloudsim.sdn.sfc.ServiceFunctionForwarder;
import org.cloudbus.cloudsim.sdn.virtualcomponents.SDNVm;

/**
 * Thuật toán Niknami (Failover Mechanism for SFC Requests in Next-Generation Networks)
 * Tác giả: Nadia Niknami et al.
 * Phục dựng lại kỹ thuật lựa chọn backup node tối ưu theo Dynamic Programming / Expected Time & Utility
 * và kích hoạt cơ chế failover / di trú (scale-out bản sao VNF sang backup host tối ưu) khi phát hiện quá tải.
 */
public class niknami {

    private static final double CPU_OVERLOAD_THRESHOLD = 0.60;
    private static final double BW_OVERLOAD_THRESHOLD = 0.60;
    private static final double HOST_CPU_CAP_THRESHOLD = 0.75;
    private static final double COOLDOWN_SECONDS = 5.0;

    private static final Map<Integer, Double> lastMigrationTime = new HashMap<>();
    private static final Map<Integer, Integer> consecutiveHighSamples = new HashMap<>();

    // =========================================================================
    // [CẤU HÌNH SỐ LẦN BACKUP HARDCODE]
    // MAX_BACKUP_PER_VNF: Số lần tối đa mỗi VNF được backup (cấp phát Standby và Switchover)
    // Mặc định là 1 (tất cả các VNF trong hệ thống đều được backup đúng 1 lần duy nhất).
    // =========================================================================
    public static final int MAX_BACKUP_PER_VNF = 20;

    // Đếm số lần đã cấp phát Standby cho từng VNF (vmId -> số lần)
    private static final Map<Integer, Integer> vnfStandbyProvisionCount = new HashMap<>();
    // Đếm số lần đã kích hoạt chuyển đổi (failover / switchover) cho từng VNF (vmId -> số lần)
    private static final Map<Integer, Integer> vnfFailoverCount = new HashMap<>();

    // Quản lý các cặp Active-Standby VNF đã được cấp phát chủ động
    private static final Map<Integer, Integer> activeToStandbyMap = new HashMap<>();

    /**
     * Thực thi thuật toán Niknami Dynamic Programming để xếp hạng và chọn ra các Host tốt nhất
     * làm Backup/Failover target cho VNF đang xét.
     *
     * @param pathMetrics Danh sách metrics của các Host ứng viên
     * @param targetVm    VM đang cần được gán/bảo vệ dự phòng
     */
    public static void decideAndSetBestNodes(List<HostMetrics> pathMetrics, SDNVm targetVm) {
        if (pathMetrics == null || pathMetrics.isEmpty()) {
            input_metrix_prediction_vm.setBestNodes(-1, -1, -1, 0.0, null);
            return;
        }

        double cpuReq = 15.0;
        double ramReq = 10.0;
        double bwReq = 10.0;
        double deadline = 1.5; // phi_k: deadline thời gian hoàn thành (giây)

        // Lọc danh sách các Host khả dụng (đủ CPU, RAM, BW)
        List<HostMetrics> validHosts = new ArrayList<>();
        for (HostMetrics m : pathMetrics) {
            if (m.cpu_free >= cpuReq && m.ram_free >= ramReq && m.bw_free >= bwReq) {
                validHosts.add(m);
            }
        }

        // Fallback nếu không có host nào đủ tài nguyên hoàn toàn
        if (validHosts.isEmpty()) {
            validHosts.addAll(pathMetrics);
        }

        // Đánh giá hàm Expected Completion Time và Utility cho từng Host theo Niknami Eq.(5)-(8)
        Map<Integer, Double> candidateScores = new HashMap<>();

        for (HostMetrics h : validHosts) {
            // 1. Độ tin cậy p_f^i (Reliability: 1 - failure_rate)
            double p_f = Math.max(0.01, Math.min(0.999, 1.0 - h.failure_rate));

            // 2. Thời gian truyền tải T_transfer (Shortest transfer time)
            double t_transfer = Math.max(0.001, (h.hops * 0.001) + (h.latency / 1000.0));

            // 3. Thời gian xử lý T_exec (Execution time)
            double t_exec = Math.max(0.001, (h.expected_wait_time / 1000.0) + (1.0 / Math.max(1.0, h.cpu_free)));

            // 4. Kỳ vọng thời gian thực thi theo Eq.(1) và Eq.(5) cho cấu trúc primary/backup:
            // T_expected = T_transfer + (p_f * T_exec) + (1 - p_f) * (T_exec + T_failover_penalty)
            double failover_penalty = 0.050; // 50ms chuyển đổi sang backup server
            double t_expected = t_transfer + (p_f * t_exec) + ((1.0 - p_f) * (t_exec + failover_penalty));

            // 5. Tính Utility U(gamma_k) theo hàm Soft/Firm Deadline (Fig. 5 & Sec. V-C):
            double psi = 100.0;
            double utility;
            if (t_expected <= deadline) {
                utility = psi;
            } else {
                utility = Math.max(0.0, psi * (1.0 - (t_expected - deadline) / (2.0 * deadline)));
            }

            // 6. Chi phí triển khai C(v_f) (Eq. 8):
            double cost = (1.0 - h.energy_efficiency) * 20.0 + h.fragmentation * 10.0 + h.queue_length * 2.0;

            // Hàm mục tiêu Niknami Eq.(8): Maximize (Utility - Cost)
            double netScore = utility - cost;
            candidateScores.put(h.node_id, netScore);
        }

        // Sắp xếp các Host theo điểm số từ cao xuống thấp
        List<Map.Entry<Integer, Double>> sortedCandidates = new ArrayList<>(candidateScores.entrySet());
        sortedCandidates.sort((e1, e2) -> Double.compare(e2.getValue(), e1.getValue()));

        int b1 = sortedCandidates.size() > 0 ? sortedCandidates.get(0).getKey() : -1;
        int b2 = sortedCandidates.size() > 1 ? sortedCandidates.get(1).getKey() : -1;
        int b3 = sortedCandidates.size() > 2 ? sortedCandidates.get(2).getKey() : -1;

        double confidence = sortedCandidates.size() > 0 ? Math.min(1.0, Math.max(0.1, sortedCandidates.get(0).getValue() / 100.0)) : 0.0;

        // Cập nhật kết quả vào input_metrix_prediction_vm
        input_metrix_prediction_vm.setBestNodes(b1, b2, b3, confidence, candidateScores);

        // [DỰ PHÒNG CHỦ ĐỘNG ACTIVE-STANDBY]:
        // Khởi tạo sẵn một bản sao Standby VNF trên Host tối ưu (b1/b2) ngay từ đầu
        if (targetVm != null) {
            proactivelyDeployStandbyVnf(targetVm, b1, b2);

            // Kiểm tra trạng thái tải hiện tại của targetVm để switchover sang standby nếu quá tải
            double cpuUtil = getVmCpuUtilization(targetVm);
            double bwUtil = getVmBwUtilization(targetVm);
            checkAndTriggerFailover(targetVm, cpuUtil, bwUtil);
        }
    }

    /**
     * Kích hoạt cơ chế failover / di trú sang backup node tối ưu đã chọn khi VNF bị quá tải.
     *
     * @param vm             SDNVm đang xét
     * @param cpuUtilization Tải CPU tức thời (0.0 - 1.0)
     * @param bwUtilization  Tải Bw tức thời (0.0 - 1.0)
     */
    public static void checkAndTriggerFailover(SDNVm vm, double cpuUtilization, double bwUtilization) {
        if (vm == null || vm.getHost() == null) {
            return;
        }

        double now = CloudSim.clock();
        int vmId = vm.getId();
        String vmName = vm.getName();

        // Kiểm tra xem VM có thuộc danh sách được scale out / failover không
        if (vmName == null || !actions.SCALE_OUT_VNF_NAMES.contains(vmName)) {
            return;
        }

        // Cooldown giữa 2 lần di trú
        double lastTime = lastMigrationTime.getOrDefault(vmId, Double.NEGATIVE_INFINITY);
        if (now - lastTime < COOLDOWN_SECONDS) {
            return;
        }

        // Kiểm tra xem VM này có phải là bản sao đã nhân bản hay không (chỉ trigger từ SF gốc)
        NetworkOperatingSystem nos = getNosForVm(vm);
        if (nos != null) {
            ServiceFunctionForwarder forwarder = actions.getSfcForwarder(nos);
            if (forwarder != null) {
                SDNVm org = forwarder.getOriginalSF(vmId);
                if (org != null && org.getId() != vmId) {
                    return;
                }
            }
        }

        // Kiểm tra ngưỡng quá tải (sustained load check)
        if (cpuUtilization > CPU_OVERLOAD_THRESHOLD || bwUtilization > BW_OVERLOAD_THRESHOLD) {
            int high = consecutiveHighSamples.getOrDefault(vmId, 0) + 1;
            consecutiveHighSamples.put(vmId, high);
            if (high < 1) {
                return;
            }
            consecutiveHighSamples.remove(vmId);

            // Kích hoạt di trú / failover sang Best Node của Niknami
            boolean success = executeMigration(vm, cpuUtilization, bwUtilization);
            XGBoostOverloadClassifier.logScaleOutEvent(vmName, vmId, success,
                    "Niknami failover/migration (cpu=" + String.format("%.2f", cpuUtilization)
                    + ", bw=" + String.format("%.2f", bwUtilization) + ")");

            if (success) {
                lastMigrationTime.put(vmId, now);
                Log.printLine(now + ": [Niknami] Successfully migrated/scaled out VM #" + vmId
                        + " [" + vmName + "] to selected optimal backup node.");
            }
        } else {
            consecutiveHighSamples.remove(vmId);
        }
    }

    /**
     * Triển khai nhân bản và chuyển tải VNF sang Host tốt nhất đã được thuật toán Niknami lựa chọn.
     */
    private static boolean executeMigration(SDNVm sdnVm, double cpuUtil, double bwUtil) {
        Host currentHost = sdnVm.getHost();
        if (currentHost == null) return false;

        SDNDatacenter dc = (SDNDatacenter) currentHost.getDatacenter();
        if (dc == null) return false;

        NetworkOperatingSystem nos = dc.getNOS();
        if (nos == null) return false;

        ServiceFunctionAutoScaler autoScaler = actions.getAutoScalerFromNOS(nos);
        if (autoScaler == null) return false;

        ServiceFunctionForwarder forwarder = actions.getForwarderFromAutoScaler(autoScaler);
        if (forwarder == null) return false;

        // Tìm candidate tốt nhất theo danh sách Best Nodes mà Niknami đã tính toán
        int[] bestNodeIds = new int[] {
            input_metrix_prediction_vm.getBestNodeId(),
            input_metrix_prediction_vm.getBestNodeId2(),
            input_metrix_prediction_vm.getBestNodeId3()
        };

        SDNHost targetHost = null;
        for (int candidateId : bestNodeIds) {
            if (candidateId < 0) continue;
            SDNHost candidate = findHostByNodeId(candidateId);
            if (candidate != null && candidate.getId() != currentHost.getId()) {
                double availMips = candidate.getAvailableMips();
                if (availMips >= sdnVm.getMips() && candidate.isSuitableForVm(sdnVm)) {
                    double hostCpuUtil = 1.0 - (availMips / candidate.getTotalMips());
                    if (hostCpuUtil < HOST_CPU_CAP_THRESHOLD) {
                        long availableBw = candidate.getAvailableBandwidth();
                        if (availableBw >= sdnVm.getBw()) {
                            targetHost = candidate;
                            break;
                        }
                    }
                }
            }
        }

        // Nếu không có node nào trong top 3 thỏa mãn, tìm host khả dụng tốt nhất
        if (targetHost == null) {
            targetHost = findAnySuitableHost(sdnVm, currentHost);
        }

        if (targetHost == null) {
            Log.printLine(CloudSim.clock() + ": [Niknami] No suitable host found for migrating VM #" + sdnVm.getId());
            return false;
        }

        // [Active-Standby Switchover]: Nếu đã có sẵn Standby VNF được cấp phát chủ động trước đó,
        // lập tức kích hoạt đưa Standby VNF vào sfPool và chuyển hướng lưu lượng (không tạo lại VM qua addExtraVm)
        int currentFailoverCount = vnfFailoverCount.getOrDefault(sdnVm.getId(), 0);
        if (currentFailoverCount >= MAX_BACKUP_PER_VNF) {
            // VNF này đã đạt giới hạn số lần backup/failover tối đa
            return false;
        }

        Integer standbyVmId = activeToStandbyMap.get(sdnVm.getId());
        if (standbyVmId != null) {
            SDNVm standbyVm = (SDNVm) NetworkOperatingSystem.findVmGlobal(standbyVmId);
            if (standbyVm != null && standbyVm.getHost() != null) {
                activateStandbyVnf(forwarder, sdnVm, standbyVm);
                vnfFailoverCount.put(sdnVm.getId(), currentFailoverCount + 1);
                String hostName = standbyVm.getHost() instanceof SDNHost ? ((SDNHost) standbyVm.getHost()).getName() : ("Host#" + standbyVm.getHost().getId());
                Log.printLine(CloudSim.clock() + ": [Niknami - Active-Standby Failover] Chuyển đổi tức thời (Switchover) từ Active VNF #" 
                        + sdnVm.getId() + " sang Standby VNF #" + standbyVm.getId() + " trên Host: " 
                        + hostName + " (Lần " + (currentFailoverCount + 1) + "/" + MAX_BACKUP_PER_VNF + ")");
                return true;
            } else {
                // Standby VNF đang trong quá trình khởi tạo (chưa gán Host xong tại t),
                // chờ vòng giám sát kế tiếp kích hoạt switchover, KHÔNG tạo thêm bản sao dự phòng nào khác
                Log.printLine(CloudSim.clock() + ": [Niknami] Standby VNF #" + standbyVmId 
                        + " đang được khởi tạo, hoãn switchover cho VM #" + sdnVm.getId());
                return false;
            }
        }

        // Đã kích hoạt failover đủ số lần tối đa hoặc không có Standby khả dụng
        if (currentFailoverCount >= MAX_BACKUP_PER_VNF) {
            return false;
        }

        // Thực hiện duplicate và chuyển giao lưu lượng SFC sang bản sao mới trên targetHost (Dự phòng động fallback khi không có standby)
        if (sdnVm instanceof ServiceFunction) {
            ServiceFunction sf = (ServiceFunction) sdnVm;
            ServiceFunction newSf = duplicateServiceFunction(sf);
            newSf.setHostName(targetHost.getName());
            forwarder.addDuplicatedSF(sf, newSf);
            forwarder.redistributeDuplicatedPathBandwidthAllChain(sf);
        } else {
            SDNVm newVm = duplicateVm(sdnVm);
            newVm.setHostName(targetHost.getName());
            forwarder.addDuplicatedVm(sdnVm, newVm);
        }

        Log.printLine(CloudSim.clock() + ": [Niknami] Migration executed for VM #" + sdnVm.getId()
                + " [" + sdnVm.getName() + "] -> Host: " + targetHost.getName());
        return true;
    }

    private static SDNHost findHostByNodeId(int nodeId) {
        if (nodeId < 0) return null;
        List<Integer> dcIds = CloudSim.getCloudResourceList();
        if (dcIds == null) return null;
        for (Integer dcId : dcIds) {
            SDNDatacenter dc = (SDNDatacenter) CloudSim.getEntity(dcId);
            if (dc == null) continue;
            List<? extends Host> hostList = dc.getHostList();
            if (hostList == null) continue;
            for (Host host : hostList) {
                if (host.getId() == nodeId && host instanceof SDNHost) {
                    return (SDNHost) host;
                }
            }
        }
        return null;
    }

    private static SDNHost findAnySuitableHost(SDNVm sdnVm, Host excludeHost) {
        List<Integer> dcIds = CloudSim.getCloudResourceList();
        if (dcIds == null) return null;
        SDNHost best = null;
        for (Integer dcId : dcIds) {
            SDNDatacenter dc = (SDNDatacenter) CloudSim.getEntity(dcId);
            if (dc == null) continue;
            for (Host h : dc.getHostList()) {
                if (excludeHost != null && h.getId() == excludeHost.getId()) continue;
                if (h instanceof SDNHost) {
                    SDNHost sdnH = (SDNHost) h;
                    if (sdnH.getAvailableMips() >= sdnVm.getMips() && sdnH.isSuitableForVm(sdnVm)) {
                        if (best == null || sdnH.getAvailableMips() > best.getAvailableMips()) {
                            best = sdnH;
                        }
                    }
                }
            }
        }
        return best;
    }

    private static ServiceFunction duplicateServiceFunction(ServiceFunction orgSf) {
        CloudletScheduler clSch = new CloudletSchedulerSpaceSharedMonitor(Configuration.TIME_OUT);
        ServiceFunction newSF = new ServiceFunction(
                SDNVm.getUniqueVmId(),
                orgSf.getUserId(), orgSf.getMips(), orgSf.getNumberOfPes(), orgSf.getRam(),
                orgSf.getBw(), orgSf.getSize(), orgSf.getVmm(), clSch,
                orgSf.getStartTime(), orgSf.getFinishTime());

        newSF.setName(orgSf.getName() + "-dup" + newSF.getId());
        newSF.setMIperOperation(orgSf.getMIperOperation());
        newSF.setMiddleboxType(orgSf.getMiddleboxType());
        return newSF;
    }

    private static SDNVm duplicateVm(SDNVm orgVm) {
        CloudletScheduler clSch = new CloudletSchedulerSpaceSharedMonitor(Configuration.TIME_OUT);
        SDNVm newVm = new SDNVm(
                SDNVm.getUniqueVmId(),
                orgVm.getUserId(), orgVm.getMips(), orgVm.getNumberOfPes(), orgVm.getRam(),
                orgVm.getBw(), orgVm.getSize(), orgVm.getVmm(), clSch,
                orgVm.getStartTime(), orgVm.getFinishTime());

        newVm.setName(orgVm.getName() + "-dup" + newVm.getId());
        return newVm;
    }

    private static NetworkOperatingSystem getNosForVm(SDNVm vm) {
        Host host = vm.getHost();
        if (host == null) return null;
        SDNDatacenter dc = (SDNDatacenter) host.getDatacenter();
        return dc == null ? null : dc.getNOS();
    }

    /**
     * Khởi tạo và cấp phát chủ động một bản sao Standby VNF trên Host tối ưu nhất do Niknami lựa chọn.
     */
    private static void proactivelyDeployStandbyVnf(SDNVm targetVm, int bestNodeId1, int bestNodeId2) {
        int vmId = targetVm.getId();
        String vmName = targetVm.getName();

        if (vmName == null || !actions.SCALE_OUT_VNF_NAMES.contains(vmName)) {
            return;
        }

        // Kiểm tra xem VNF này đã được cấp phát Standby đủ số lần cấu hình chưa
        int provisionedCount = vnfStandbyProvisionCount.getOrDefault(vmId, 0);
        if (provisionedCount >= MAX_BACKUP_PER_VNF) {
            return;
        }

        Host currentHost = targetVm.getHost();
        if (currentHost == null) return;

        SDNDatacenter dc = (SDNDatacenter) currentHost.getDatacenter();
        if (dc == null) return;

        NetworkOperatingSystem nos = dc.getNOS();
        if (nos == null) return;

        // Chọn host đích tối ưu khác host hiện tại của active VNF
        SDNHost targetHost = null;
        int[] candidates = new int[] { bestNodeId1, bestNodeId2 };
        for (int cId : candidates) {
            if (cId < 0) continue;
            SDNHost h = findHostByNodeId(cId);
            if (h != null && h.getId() != currentHost.getId()) {
                if (h.getAvailableMips() >= targetVm.getMips() && h.isSuitableForVm(targetVm)) {
                    targetHost = h;
                    break;
                }
            }
        }

        if (targetHost == null) {
            targetHost = findAnySuitableHost(targetVm, currentHost);
        }

        if (targetHost == null) {
            return; // Chưa tìm được host phù hợp tại thời điểm này
        }

        // Tạo VNF bản sao (Standby VNF)
        SDNVm standbyVm = null;
        if (targetVm instanceof ServiceFunction) {
            ServiceFunction sf = (ServiceFunction) targetVm;
            ServiceFunction newSf = duplicateServiceFunction(sf);
            newSf.setName(sf.getName() + "-standby" + newSf.getId());
            newSf.setHostName(targetHost.getName());
            standbyVm = newSf;
        } else {
            SDNVm newVm = duplicateVm(targetVm);
            newVm.setName(targetVm.getName() + "-standby" + newVm.getId());
            newVm.setHostName(targetHost.getName());
            standbyVm = newVm;
        }

        // Đăng ký quan hệ ánh xạ vào sfOriginalMap trước khi addExtraVm
        // để khi NOS nhận callback processVmCreateDynamicAck, forwarder tìm được orgSf
        registerSfOriginalMapping(targetVm, standbyVm);

        // Cấp phát Standby VM vào mạng thông qua NOS
        nos.addExtraVm(standbyVm, nos);

        vnfStandbyProvisionCount.put(vmId, provisionedCount + 1);
        activeToStandbyMap.put(vmId, standbyVm.getId());

        Log.printLine(CloudSim.clock() + ": [Niknami - Proactive Redundancy] Đã cấp phát Standby VNF #" 
                + standbyVm.getId() + " [" + standbyVm.getName() + "] trên Host tối ưu: " 
                + targetHost.getName() + " để dự phòng cho Active VNF #" + vmId 
                + " (Lần " + (provisionedCount + 1) + "/" + MAX_BACKUP_PER_VNF + ")");
    }

    /**
     * Đăng ký ánh xạ standby VM -> original VM vào ServiceFunctionForwarder.sfOriginalMap qua reflection.
     */
    private static void registerSfOriginalMapping(SDNVm orgVm, SDNVm standbyVm) {
        try {
            Field sfOriginalMapField = ServiceFunctionForwarder.class.getDeclaredField("sfOriginalMap");
            sfOriginalMapField.setAccessible(true);
            @SuppressWarnings("unchecked")
            Map<Integer, SDNVm> sfOriginalMap = (Map<Integer, SDNVm>) sfOriginalMapField.get(null);
            sfOriginalMap.put(orgVm.getId(), orgVm);
            sfOriginalMap.put(standbyVm.getId(), orgVm);
        } catch (Exception e) {
            Log.printLine("[Niknami] Cảnh báo: Không thể đăng ký sfOriginalMap qua reflection: " + e.getMessage());
        }
    }

    /**
     * Kích hoạt chuyển đổi Standby VNF sang trạng thái Active (đưa vào sfPool và phân phối lại băng thông SFC).
     */
    private static void activateStandbyVnf(ServiceFunctionForwarder forwarder, SDNVm orgVm, SDNVm standbyVm) {
        try {
            Field sfPoolField = ServiceFunctionForwarder.class.getDeclaredField("sfPool");
            sfPoolField.setAccessible(true);
            @SuppressWarnings("unchecked")
            Map<Integer, List<SDNVm>> sfPool = (Map<Integer, List<SDNVm>>) sfPoolField.get(forwarder);

            List<SDNVm> sfList = sfPool.get(orgVm.getId());
            if (sfList == null) {
                sfList = new ArrayList<>();
                sfList.add(orgVm);
            }
            if (!sfList.contains(standbyVm)) {
                sfList.add(standbyVm);
            }
            sfPool.put(orgVm.getId(), sfList);

            Field orgSfCounterField = ServiceFunctionForwarder.class.getDeclaredField("orgSfCounter");
            orgSfCounterField.setAccessible(true);
            @SuppressWarnings("unchecked")
            Map<Integer, Long> orgSfCounter = (Map<Integer, Long>) orgSfCounterField.get(forwarder);
            if (orgSfCounter.get(orgVm.getId()) == null) {
                orgSfCounter.put(orgVm.getId(), 0L);
            }

            if (orgVm instanceof ServiceFunction) {
                forwarder.redistributeDuplicatedPathBandwidthAllChain((ServiceFunction) orgVm);
            } else {
                forwarder.redistributeDuplicatedPathBandwidthAllVm(orgVm.getId());
            }
        } catch (Exception e) {
            Log.printLine("[Niknami] Lỗi khi kích hoạt Standby VNF vào sfPool: " + e.getMessage());
        }
    }

    private static double getVmCpuUtilization(SDNVm vm) {
        if (vm == null || vm.getMonitoringValuesVmCPUUtilization() == null) return 0.0;
        List<Double> vals = vm.getMonitoringValuesVmCPUUtilization().getValues();
        return (vals == null || vals.isEmpty()) ? 0.0 : vals.get(vals.size() - 1);
    }

    private static double getVmBwUtilization(SDNVm vm) {
        if (vm == null || vm.getMonitoringValuesVmBwUtilization() == null) return 0.0;
        List<Double> vals = vm.getMonitoringValuesVmBwUtilization().getValues();
        if (vals == null || vals.isEmpty()) return 0.0;
        double bwRate = vals.get(vals.size() - 1);
        return vm.getBw() == 0 ? 0.0 : (bwRate / (double) vm.getBw()) / 100.0;
    }
}
