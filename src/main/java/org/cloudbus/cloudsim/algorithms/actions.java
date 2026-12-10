package org.cloudbus.cloudsim.algorithms;

import org.cloudbus.cloudsim.*;
import org.cloudbus.cloudsim.core.CloudSim;
import org.cloudbus.cloudsim.sdn.CloudletSchedulerSpaceSharedMonitor;
import org.cloudbus.cloudsim.sdn.Configuration;
import org.cloudbus.cloudsim.sdn.physicalcomponents.SDNDatacenter;
import org.cloudbus.cloudsim.sdn.physicalcomponents.SDNHost;
import org.cloudbus.cloudsim.sdn.sfc.ServiceFunction;
import org.cloudbus.cloudsim.sdn.sfc.ServiceFunctionAutoScaler;
import org.cloudbus.cloudsim.sdn.sfc.ServiceFunctionForwarder;
import org.cloudbus.cloudsim.sdn.virtualcomponents.SDNVm;
import org.cloudbus.cloudsim.sdn.nos.NetworkOperatingSystem;

import java.lang.reflect.Field;
import java.util.*;

public class actions {
    private static final double CPU_UTILIZATION_THRESHOLD = 0.75; // 80%
    private static final double BW_UTILIZATION_THRESHOLD = 0.75; // 80%

    private static boolean USE_BEST_NODE_FOR_SCALE_OUT = false;

    public static void setUseBestNodeForScaleOut(boolean use) {
        USE_BEST_NODE_FOR_SCALE_OUT = use;
    }

    public static boolean isUseBestNodeForScaleOut() {
        return USE_BEST_NODE_FOR_SCALE_OUT;
    }

    /** Các nút xử lý được phép scale out (tăng số lượng instance ngang) khi phản ứng lỗi.
     *  Không chỉ middlebox fw1 — cả 3 VM xử lý cloudlet (vm01/02/03) đều là điểm nghẽn CPU. */
    public static final Set<String> SCALE_OUT_VNF_NAMES =
            new HashSet<>(Arrays.asList(    "fw-01",
        "ids-01",
        "dpi-01",
        "lb-01"
            ));

    /** Số instance tối đa cho mỗi nút (bản gốc + các bản sao). */
    public static final int MAX_DUPLICATES = 3;

    /**
     * Get the best node ID selected by the prediction API.
     */
    public static int getBestNodeId(int vmId) {
        if(vmId == 0) {
            return input_metrix_prediction_vm.getBestNodeId();
        } else if(vmId == 1) {
            return input_metrix_prediction_vm.getBestNodeId2();
        } else if(vmId == 2) {
            return input_metrix_prediction_vm.getBestNodeId3();
        } else {
            return input_metrix_prediction_vm.getBestNodeId();
        }
     }
   

    /**
     * Get the best node ID selected by the prediction API.
     */
    public static double getBestNodeConfidence() {
        return input_metrix_prediction_vm.getBestNodeConfidence();
    }

    /**
     * Get Q-values of all nodes from the last prediction API call.
     */
    public static Map<String, Double> getBestNodeQValues() {
        return input_metrix_prediction_vm.getBestNodeQValues();
    }

    /**
     * Find the BEST host for a VM: among all hosts that can still fit the VM and stay
     * below the CPU utilization threshold, return the least loaded one.
     */
    public static Host findSuitableHost(int vmId, double cpuUtil, double bwUtil) {
        return findSuitableHost(vmId, cpuUtil, bwUtil, new HashMap<Integer,Integer>());
    }

    /**
     * Find a host by its node id across all datacenters.
     */
    private static SDNHost findHostByNodeId(int nodeId) {
        if (nodeId < 0) {
            return null;
        }
        List<Integer> dcIds = CloudSim.getCloudResourceList();
        if (dcIds == null) {
            return null;
        }
        for (Integer dcId : dcIds) {
            SDNDatacenter dc = (SDNDatacenter) CloudSim.getEntity(dcId);
            if (dc == null) {
                continue;
            }
            List<? extends Host> hostList = dc.getHostList();
            if (hostList == null) {
                continue;
            }
            for (Host host : hostList) {
                if (host.getId() == nodeId) {
                    return (SDNHost) host;
                }
            }
        }
        return null;
    }

    private static SDNHost randomizedFindSuitableHost(SDNVm sdnVm, Host excludeHost, Map<Integer,Integer> reserved) {
        List<SDNHost> candidates = new ArrayList<>();
        List<Integer> dcIdList = CloudSim.getCloudResourceList();
        if (dcIdList != null) {
            for (Integer dcId : dcIdList) {
                SDNDatacenter datacenter = (SDNDatacenter) CloudSim.getEntity(dcId);
                if (datacenter == null) continue;
                for (Host h : datacenter.getHostList()) {
                    if (excludeHost != null && h.getId() == excludeHost.getId()) continue;
                    candidates.add((SDNHost) h);
                }
            }
        }

        if (candidates.isEmpty()) return null;

        Random random = new Random();
        SDNHost candidate = candidates.get(random.nextInt(candidates.size()));
        if (candidate.isSuitableForVm(sdnVm)) {
            int reservedHere = reserved.getOrDefault(candidate.getId(), 0);
            double availMips = candidate.getAvailableMips() - reservedHere * sdnVm.getMips();
            if (availMips >= sdnVm.getMips()) {
                double hostCpuUtil = 1.0 - (availMips / candidate.getTotalMips());
                if (hostCpuUtil < CPU_UTILIZATION_THRESHOLD) {
                    long availableBw = candidate.getAvailableBandwidth();
                    if (availableBw >= sdnVm.getBw()) {
                        return candidate;
                    }
                }
            }
        }
        return null;
    }
        private static SDNHost TheBestFindSuitableHost(SDNVm sdnVm, Host excludeHost, Map<Integer,Integer> reserved) {
        List<SDNHost> candidates = new ArrayList<>();
        List<Integer> dcIdList = CloudSim.getCloudResourceList();
        if (dcIdList != null) {
            for (Integer dcId : dcIdList) {
                SDNDatacenter datacenter = (SDNDatacenter) CloudSim.getEntity(dcId);
                if (datacenter == null) continue;
                for (Host h : datacenter.getHostList()) {
                    if (excludeHost != null && h.getId() == excludeHost.getId()) continue;
                    candidates.add((SDNHost) h);
                }
            }
        }

        if (candidates.isEmpty()) return null;

        SDNHost theBest = candidates.get(0);
        for(SDNHost h : candidates){
        if(theBest.getAvailableMips() < h.getAvailableMips()) theBest = h; 
        }
        return theBest;
    }
    

    public static Host findSuitableHost(int vmId, double cpuUtil, double bwUtil, Map<Integer,Integer> reserved) {
        // Find the VM globally
        Vm vm = NetworkOperatingSystem.findVmGlobal(vmId);
        if (vm == null) {
            Log.printLine("VM #" + vmId + " not found globally");
            return null;
        }

        SDNVm sdvVm = (SDNVm) vm;

        // Get all datacenters from CloudSim
        List<Integer> dcIdList = CloudSim.getCloudResourceList();
        if (dcIdList == null || dcIdList.isEmpty()) {
            Log.printLine("No datacenters found");
            return null;
        }

        // Get source host to exclude it
        Host sourceHost = sdvVm.getHost();

        Host bestHost = null;
        double bestUtilization = Double.POSITIVE_INFINITY;
        long bestFreeBw = -1;

        // Find the best host with enough resources (least CPU utilization, then most free BW)
        for (Integer dcId : dcIdList) {
            SDNDatacenter dc = (SDNDatacenter) CloudSim.getEntity(dcId);
            if (dc == null) continue;

            List<? extends Host> hostList = dc.getHostList();

            for (Host host : hostList) {
                // Skip source host
                if (sourceHost != null && host.getId() == sourceHost.getId()) {
                    continue;
                }

                SDNHost sdnHost = (SDNHost) host;

                // Check if host has enough resources for this VM
                if (sdnHost.isSuitableForVm(sdvVm)) {
                    int reservedHere = reserved.getOrDefault(host.getId(), 0);
                    double availMips = sdnHost.getAvailableMips() - reservedHere * sdvVm.getMips();
                    if(availMips < sdvVm.getMips()) continue;
                    // Check host utilization - avoid overloaded hosts
                    double hostCpuUtil = 1.0 - (availMips / sdnHost.getTotalMips());
                    if (hostCpuUtil < actions.CPU_UTILIZATION_THRESHOLD) {
                        // Also check bandwidth availability
                        long availableBw = sdnHost.getAvailableBandwidth();
                        if (availableBw >= sdvVm.getBw()) {
                            if (hostCpuUtil < bestUtilization
                                    || (hostCpuUtil == bestUtilization && availableBw > bestFreeBw)) {
                                bestUtilization = hostCpuUtil;
                                bestFreeBw = availableBw;
                                bestHost = sdnHost;
                            }
                        }
                    }
                }
            }
        }

        if (bestHost == null) {
            Log.printLine("VM #" + vmId + " cannot find a suitable host");
        }
        return bestHost;
    }

    /**
     * Horizontal scale out: create a duplicate of a processing instance (ServiceFunction
     * VNF hoặc VM endpoint) and place it on the best available host. Up to MAX_DUPLICATES
     * instances are allowed per node.
     *
     * The duplicate is created asynchronously by the datacenter (SDN_VM_CREATE_DYNAMIC),
     * exactly like ServiceFunctionAutoScaler.vmScaleUp() does. The best host is selected
     * with actions.findSuitableHost() and requested through SDNVm.setHostName(), which is
     * honored by LFF-style allocation policies (e.g. VmAllocationPolicyCombinedLeastFullFirst,
     * used by SimpleExample). After the copy is created, the forwarder updates the request
     * flow (round-robin load balancing) and redistributes bandwidth so traffic is routed
     * through both the original and the copy.
     *
     * Returns true if the duplicate was scheduled.
     */
    public static boolean scaleOutVm(int vmId, double cpuUtil, double bwUtil) {
        return scaleOutVm(vmId, cpuUtil, bwUtil, 1);
    }

    /**
     * Horizontal scale out batch: mở rộng nhiều instance trong một lần phản ứng.
     * Vòng lặp tự dừng khi: (1) hết host phù hợp (findSuitableHost trả null),
     * (2) đạt MAX_DUPLICATES instance, (3) VM không thuộc SCALE_OUT_VNF_NAMES.
     *
     * Returns true nếu ít nhất một bản sao được lập lịch.
     */
    public static boolean scaleOutVm(int vmId, double cpuUtil, double bwUtil, int count) {
        boolean any = false;
        Map<Integer,Integer> reserved = new HashMap<Integer,Integer>();
        for(int i = 0; i < count; i++) {
            Vm vm = NetworkOperatingSystem.findVmGlobal(vmId);
            if(vm == null) break;
            SDNVm sdnVm = (SDNVm) vm;
            String vmName = sdnVm.getName();
            if(vmName == null || !SCALE_OUT_VNF_NAMES.contains(vmName)) break;
            Host host = sdnVm.getHost();
            if(host == null) break;
            SDNDatacenter dc = (SDNDatacenter) host.getDatacenter();
            NetworkOperatingSystem nos = dc.getNOS();
            if(nos == null) break;
            ServiceFunctionAutoScaler autoScaler = getAutoScalerFromNOS(nos);
            if(autoScaler == null) break;
            ServiceFunctionForwarder forwarder = getForwarderFromAutoScaler(autoScaler);
            if(forwarder == null) break;
        
            SDNHost sdnBestHost = null;
            if("chudong-topsis".equals(input_metrix_prediction_vm.Chienthuat)) {
                for(int j = 0; j < 3; j++){
                    int bestNodeId = getBestNodeId(j);
                    SDNHost candidate = findHostByNodeId(bestNodeId);
                    if (candidate != null && candidate.getId() != host.getId()) {
                        int reservedHere = reserved.getOrDefault(candidate.getId(), 0);
                        double availMips = candidate.getAvailableMips() - reservedHere * sdnVm.getMips();
                        if (availMips >= sdnVm.getMips() && candidate.isSuitableForVm(sdnVm)) {
                            double hostCpuUtil = 1.0 - (availMips / candidate.getTotalMips());
                            if (hostCpuUtil < CPU_UTILIZATION_THRESHOLD) {
                                long availableBw = candidate.getAvailableBandwidth();
                                if (availableBw >= sdnVm.getBw()) {
                                    sdnBestHost = candidate;
                                    break;
                                }
                            }
                        }
                    }
                }
            } else if ("chudong-random".equals(input_metrix_prediction_vm.Chienthuat)){
                sdnBestHost = randomizedFindSuitableHost(sdnVm, host, reserved);
            } else {
              sdnBestHost = TheBestFindSuitableHost(sdnVm, host, reserved);
                if (sdnBestHost == null) {
                    Log.printLine(CloudSim.clock() + ": No suitable random host for VM #" + vmId);
                    break;
                }
            }
          

            if(vm instanceof ServiceFunction) {
                ServiceFunction sf = (ServiceFunction) vm;
                ServiceFunction newSf = duplicateServiceFunction(sf);
                newSf.setHostName(sdnBestHost.getName());
                forwarder.addDuplicatedSF(sf, newSf);
                forwarder.redistributeDuplicatedPathBandwidthAllChain(sf);
            } else {
                SDNVm newVm = duplicateVm(sdnVm);
                newVm.setHostName(sdnBestHost.getName());
                forwarder.addDuplicatedVm(sdnVm, newVm);
                // endpoint: cloudlet chia trực tiếp, KHÔNG redistribute bandwidth SFC (tránh tạo channel 0 bw)
            }
            reserved.put(sdnBestHost.getId(), reserved.getOrDefault(sdnBestHost.getId(), 0) + 1);
            any = true;
            Log.printLine(CloudSim.clock() + ": Scale out VM #" + vmId + " [" + vmName + "] batch " + (i+1) + "/" + count + " on " + sdnBestHost.getName());
        }
        return any;
    }

    /**
     * Get ServiceFunctionAutoScaler from NOS using reflection (protected field)
     */
    public static ServiceFunctionAutoScaler getAutoScalerFromNOS(NetworkOperatingSystem nos) {
        try {
            Field field = NetworkOperatingSystem.class.getDeclaredField("sfcScaler");
            field.setAccessible(true);
            return (ServiceFunctionAutoScaler) field.get(nos);
        } catch (Exception e) {
            Log.printLine("Error accessing autoScaler from NOS: " + e.getMessage());
            return null;
        }
    }

    /**
     * Get ServiceFunctionForwarder from AutoScaler using reflection (protected field)
     */
    public static ServiceFunctionForwarder getForwarderFromAutoScaler(ServiceFunctionAutoScaler autoScaler) {
        try {
            Field field = ServiceFunctionAutoScaler.class.getDeclaredField("sfForwarder");
            field.setAccessible(true);
            return (ServiceFunctionForwarder) field.get(autoScaler);
        } catch (Exception e) {
            Log.printLine("Error accessing forwarder from autoScaler: " + e.getMessage());
            return null;
        }
    }

    /**
     * Get the ServiceFunctionForwarder that manages a given NOS.
     */
    public static ServiceFunctionForwarder getSfcForwarder(NetworkOperatingSystem nos) {
        ServiceFunctionAutoScaler autoScaler = getAutoScalerFromNOS(nos);
        if (autoScaler == null) {
            return null;
        }
        return getForwarderFromAutoScaler(autoScaler);
    }

    /**
     * Create a duplicate ServiceFunction VM for horizontal scaling
     * Mirrors ServiceFunctionAutoScaler.duplicateSF logic
     */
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

    /**
     * Create a duplicate regular VM (endpoint, e.g. vm01/02/03) with identical capacity,
     * used for horizontal scaling of the processing nodes.
     */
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

}
