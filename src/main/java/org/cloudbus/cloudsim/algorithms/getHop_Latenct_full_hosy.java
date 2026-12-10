package org.cloudbus.cloudsim.algorithms;

import org.cloudbus.cloudsim.Host;
import org.cloudbus.cloudsim.Vm;
import org.cloudbus.cloudsim.CloudletScheduler;
import org.cloudbus.cloudsim.ResCloudlet;
import org.cloudbus.cloudsim.core.CloudSim;
import org.cloudbus.cloudsim.sdn.physicalcomponents.Link;
import org.cloudbus.cloudsim.sdn.physicalcomponents.Node;
import org.cloudbus.cloudsim.sdn.physicalcomponents.SDNHost;
import org.cloudbus.cloudsim.sdn.physicalcomponents.SDNDatacenter;
import org.cloudbus.cloudsim.sdn.nos.NetworkOperatingSystem;
import org.cloudbus.cloudsim.sdn.sfc.ServiceFunction;

import java.util.*;
import java.util.Collections;

/**
 * Various helper methods for retrieving host and network metrics used in VM placement and VNF allocation decisions.
 */
public class getHop_Latenct_full_hosy {

    public static class HostMetrics {
        public int node_id;
        public double cpu_free;
        public double ram_free;
        public double bw_free;
        public double failure_rate;
        public double latency;
        public int hops;
        public int queue_length;
        public double expected_wait_time;
        public double timeout_rate;
        public int active_vnf_count;
        public double predicted_util;
        public double energy_efficiency;
        public double fragmentation;
        public double path_bottleneck_bw;
    }

    // ... existing methods unchanged until we insert new helpers ...

    /**
     * Lấy danh sách tất cả các host trong hệ thống.
     *
     * @return danh sách các host (SDNHost)
     */
    private static List<SDNHost> getAllHosts() {
        List<SDNHost> hosts = new ArrayList<>();
        List<Integer> dcIds = CloudSim.getCloudResourceList();
        if (dcIds == null) {
            return hosts;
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
                if (host instanceof SDNHost) {
                    hosts.add((SDNHost) host);
                }
            }
        }
        return hosts;
    }

    /**
     * Tính độ trễ (latency) giữa hai host trên đường đi ngắn nhất.
     *
     * @param src host nguồn
     * @param dst host đích
     * @return latency (giây), 0 nếu cùng host hoặc không tìm được đường
     */
    public static double getHostLatencyBetweenHosts(SDNHost src, SDNHost dst) {
        if (src == null || dst == null) {
            return 0.0;
        }
        if (src.equals(dst)) {
            return NetworkOperatingSystem.latencyWithinSameHost * 0.001;
        }
        double latencySec = NetworkOperatingSystem.latencyWithinSameHost * 0.001;
        Node current = src;
        Set<Node> visited = new HashSet<>();
        visited.add(current);
        while (current != null && !current.equals(dst)) {
            List<Link> nextLinks = current.getRoute(dst);
            if (nextLinks == null || nextLinks.isEmpty()) {
                break;
            }
            Link nextLink = nextLinks.get(0);
            latencySec += nextLink.getLatencyInSeconds();
            Node nextHop = nextLink.getOtherNode(current);
            current = nextHop;
            if (visited.contains(current)) {
                break;
            }
            visited.add(current);
        }
        return latencySec;
    }

    /**
     * Tính số hop giữa hai host trên đường đi ngắn nhất.
     *
     * @param src host nguồn
     * @param dst host đích
     * @return số hop, -1 nếu không tìm được đường
     */
    public static int getHostHopsBetweenHosts(SDNHost src, SDNHost dst) {
        if (src == null || dst == null) {
            return -1;
        }
        if (src.equals(dst)) {
            return 0;
        }
        int hops = 0;
        Node current = src;
        Set<Node> visited = new HashSet<>();
        visited.add(current);
        while (current != null && !current.equals(dst)) {
            List<Link> nextLinks = current.getRoute(dst);
            if (nextLinks == null || nextLinks.isEmpty()) {
                return -1;
            }
            hops++;
            Node nextHop = nextLinks.get(0).getOtherNode(current);
            current = nextHop;
            if (visited.contains(current)) {
                return -1;
            }
            visited.add(current);
        }
        return hops;
    }

    /**
     * Tính độ trễ trung bình từ một host tới tất cả các host khác trong hệ thống.
     *
     * @param host host cần tính
     * @return latency trung bình (giây)
     */
    public static double getAverageHostLatencyToAllHosts(SDNHost host) {
        if (host == null) {
            return 0.0;
        }
        List<SDNHost> allHosts = getAllHosts();
        if (allHosts.isEmpty()) {
            return 0.0;
        }
        double total = 0.0;
        int count = 0;
        for (SDNHost dst : allHosts) {
            if (!dst.equals(host)) {
                double latency = getHostLatencyBetweenHosts(host, dst);
                total += latency;
                count++;
            }
        }
        return count > 0 ? total / count : 0.0;
    }

    /**
     * Tính số hop trung bình từ một host tới tất cả các host khác trong hệ thống.
     *
     * @param host host cần tính
     * @return hop trung bình (làm tròn xuống int), -1 nếu không có host khác
     */
    public static int getAverageHostHopToAllHosts(SDNHost host) {
        if (host == null) {
            return -1;
        }
        List<SDNHost> allHosts = getAllHosts();
        if (allHosts.size() <= 1) {
            return -1;
        }
        int total = 0;
        int count = 0;
        for (SDNHost dst : allHosts) {
            if (!dst.equals(host)) {
                int hops = getHostHopsBetweenHosts(host, dst);
                if (hops >= 0) {
                    total += hops;
                    count++;
                }
            }
        }
        return count > 0 ? total / count : -1;
    }

    // ... existing methods from getHostsOnShortestPath onwards remain unchanged until we reach getAllHostMetrics ...

    /**
     * Lấy node id của host dưới dạng int.
     */
    public static int getNodeId(SDNHost host) {
        if (host == null) {
            return -1;
        }
        return host.getId();
    }

    /**
     * Tính phần trăm CPU còn trống (0.0 - 100.0).
     */
    public static double getCpuFree(SDNHost host) {
        if (host == null) {
            return 0.0;
        }
        double totalMips = host.getTotalMips();
        if (totalMips <= 0) {
            return 0.0;
        }
        double availableMips = host.getVmScheduler().getAvailableMips();
        double cpuFree = availableMips / totalMips;
        double clamped = Math.max(0.0, Math.min(1.0, cpuFree));
        return clamped * 100.0;
    }

    /**
     * Tính phần trăm RAM còn trống (0.0 - 100.0).
     */
    public static double getRamFree(SDNHost host) {
        if (host == null) {
            return 0.0;
        }
        long totalRam = host.getRamProvisioner().getRam();
        if (totalRam <= 0) {
            return 0.0;
        }
        long availableRam = host.getRamProvisioner().getAvailableRam();
        return ((double) availableRam / totalRam) * 100.0;
    }

    /**
     * Tính phần trăm BW còn trống (0.0 - 100.0).
     */
    public static double getBwFree(SDNHost host) {
        if (host == null) {
            return 0.0;
        }
        long totalBw = host.getBwProvisioner().getBw();
        if (totalBw <= 0) {
            return 0.0;
        }
        long availableBw = host.getBwProvisioner().getAvailableBw();
        return ((double) availableBw / totalBw) * 100.0;
    }

    /**
     * Tính tỷ lệ failure dựa trên thời gian host bị quá tải / tổng thời gian vận hành.
     */
    public static double getFailureRate(SDNHost host) {
        if (host == null) {
            return 0.0;
        }
        double overloaded = host.overloadLoggerGetOverloadedDuration();
        double total = host.overloadLoggerGetTotalDuration();
        if (total <= 0) {
            return 0.0;
        }
        return Math.max(0.0, Math.min(1.0, overloaded / total));
    }

    /**
     * Tính tổng số cloudlet đang chờ + đang chạy trong tất cả VM của host.
     */
    public static int getQueueLength(SDNHost host) {
        if (host == null) {
            return 0;
        }
        int queueLength = 0;
        for (org.cloudbus.cloudsim.Vm vm : host.getVmList()) {
            if (vm.getCloudletScheduler() != null) {
                queueLength += vm.getCloudletScheduler().getCloudletExecList().size();
            }
        }
        return queueLength;
    }

    /**
     * Dự kiến thời gian chờ (giây) dựa trên queue_length và MIPS khả dụng.
     */
    public static double getExpectedWaitTime(SDNHost host) {
        if (host == null) {
            return 0.0;
        }
        int queueLength = getQueueLength(host);
        double availableMips = host.getVmScheduler().getAvailableMips();
        if (availableMips <= 0) {
            return queueLength * 0.1;
        }
        return (queueLength / availableMips) * 1000.0;
    }

    /**
     * Tỷ lệ timeout lịch sử của host, tính từ danh sách cloudlet bị timeout
     * trên tất cả VM của host. Sử dụng getCloudletFailedList() từ scheduler
     * mà không gọi getFailedCloudlet() để tránh xóa dữ liệu timeout.
     *
     * @param host host cần tính
     * @return timeout_rate trong [0.0, 1.0], 0.0 nếu không có dữ liệu
     */
    public static double getTimeoutRate(SDNHost host) {
        if (host == null) {
            return 0.0;
        }

        int totalTimeouts = 0;
        int totalProcessed = 0;

        for (Vm vm : host.getVmList()) {
            CloudletScheduler scheduler = vm.getCloudletScheduler();
            if (scheduler == null) {
                continue;
            }

            List<? extends ResCloudlet> failedList = scheduler.getCloudletFailedList();
            totalTimeouts += failedList.size();

            totalProcessed += scheduler.getCloudletFinishedList().size()
                    + failedList.size()
                    + scheduler.getCloudletExecList().size()
                    + scheduler.getCloudletWaitingList().size()
                    + scheduler.getCloudletPausedList().size();
        }

        if (totalProcessed == 0) {
            return 0.0;
        }

        double rate = (double) totalTimeouts / totalProcessed;
        return Math.max(0.0, Math.min(1.0, rate));
    }

    /**
     * Số lượng VNF (VM) đang chạy trên host.
     */
    public static int getActiveVnfCount(SDNHost host) {
        if (host == null) {
            return 0;
        }
        return host.getVmList().size();
    }

    /**
     * Dự báo utilization (LSTM). Nếu không có mô� hình sẵn, fallback về
     * utilization hiện tại từ monitoring.
     */
    public static double getPredictedUtil(SDNHost host) {
        if (host == null) {
            return 0.0;
        }
        List<Double> values = host.getMonitoringValuesHostCPUUtilization().getValues();
        if (values == null || values.isEmpty()) {
            return 0.0;
        }
        return values.get(values.size() - 1);
    }

    /**
     * Hiệu suất năng lượng chuẩn hóa về [0, 1] dựa trên utilization hiện tại.
     * Khi utilization thấp -> hiệu suất cao, ngược lại hiệu suất thấp.
     */
    public static double getEnergyEfficiency(SDNHost host) {
        if (host == null) {
            return 0.0;
        }
        double cpuFreeRatio = getCpuFree(host) / 100.0;
        double utilization = 1.0 - cpuFreeRatio;
        double efficiency = 1.0 - utilization;
        return Math.max(0.0, Math.min(1.0, efficiency));
    }

    /**
     * Độ phân mảnh tài nguyên: trung bình bình phương (1 - free_ratio) của CPU, RAM, BW.
     * Giá trị nằm trong [0, 1].
     */
    public static double getFragmentation(SDNHost host) {
        if (host == null) {
            return 0.0;
        }
        double cpuFrag = Math.pow(1.0 - getCpuFree(host) / 100.0, 2.0);
        double ramFrag = Math.pow(1.0 - getRamFree(host) / 100.0, 2.0);
        double bwFrag = Math.pow(1.0 - getBwFree(host) / 100.0, 2.0);
        return Math.max(0.0, Math.min(1.0, (cpuFrag + ramFrag + bwFrag) / 3.0));
    }

    /**
      * Lấy metrics cho TẤT CẢ host trong hệ thống (không cần tham số đầu vào).
      * Mỗi phần tử trong mảng là một HostMetrics chứa:
      * - node_id: id của host
      * - cpu_free: % CPU còn trống
      * - ram_free: % RAM còn trống
      * - bw_free: % BW còn trống
      * - failure_rate: xác suất failure (0.0 - 1.0)
      * - latency: độ trễ trung bình từ host này tới tất cả các host khác (giây)
      * - hops: số hop trung bình từ host này tới tất cả các host khác
      * - queue_length: số cloudlet đang chờ + đang chạy
      * - expected_wait_time: thời gian chờ dự kiến (giây)
      * - timeout_rate: tỷ lệ timeout lịch sử
      * - active_vnf_count: số VNF đang chạy
      * - predicted_util: dự báo utilization (LSTM)
      * - energy_efficiency: hiệu suất năng lượng
      * - fragmentation: độ phân mảnh tài nguyên
      * - path_bottleneck_bw: BW nhỏ nhất dọc đường từ source đến host (bps), 0 nếu không có source/không tìm được đường
      *
      * @param source host nguồn dùng để tính path bottleneck, có thể null
      * @return List<HostMetrics> - danh sách metrics của tất cả host
      */
     public static List<HostMetrics> getAllHostMetrics(Node source) {
         List<HostMetrics> metricsList = new ArrayList<>();

         List<Integer> dcIds = CloudSim.getCloudResourceList();
         if (dcIds == null) {
             return metricsList;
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
                 if (host instanceof SDNHost) {
                     SDNHost sdnHost = (SDNHost) host;
                     HostMetrics metrics = new HostMetrics();
                     metrics.node_id = getNodeId(sdnHost);
                     metrics.cpu_free = getCpuFree(sdnHost);
                     metrics.ram_free = getRamFree(sdnHost);
                     metrics.bw_free = getBwFree(sdnHost);
                     metrics.failure_rate = getFailureRate(sdnHost);
                     metrics.latency = getAverageHostLatencyToAllHosts(sdnHost);
                     metrics.hops = getAverageHostHopToAllHosts(sdnHost);
                     metrics.queue_length = getQueueLength(sdnHost);
                     metrics.expected_wait_time = getExpectedWaitTime(sdnHost);
                     metrics.timeout_rate = getTimeoutRate(sdnHost);
                     metrics.active_vnf_count = getActiveVnfCount(sdnHost);
                     metrics.predicted_util = getPredictedUtil(sdnHost);
                     metrics.energy_efficiency = getEnergyEfficiency(sdnHost);
                     metrics.fragmentation = getFragmentation(sdnHost);
                     metrics.path_bottleneck_bw = getPathBottleneckBw(source, sdnHost);
                     metricsList.add(metrics);
                 }
             }
         }

         return metricsList;
     }

    /**
      * Tính bottleneck bandwidth dọc đường đi ngắn nhất từ src đến dst.
      * Trả về bps. Nếu không có đường hoặc lỗi, trả về 0.
      */
     public static double getPathBottleneckBw(Node src, SDNHost dst) {
         if (src == null || dst == null) {
             return 0.0;
         }
         if (src.equals(dst)) {
             return dst.getBwProvisioner().getAvailableBw();
         }

         double bottleneck = Double.MAX_VALUE;
         Node current = src;
         Set<Node> visited = new HashSet<>();
         visited.add(current);

         while (current != null && !current.equals(dst)) {
             List<Link> nextLinks = current.getRoute(dst);
             if (nextLinks == null || nextLinks.isEmpty()) {
                 break;
             }
             Link nextLink = nextLinks.get(0);
             double freeBw = nextLink.getFreeBandwidth(current);
             if (freeBw < bottleneck) {
                 bottleneck = freeBw;
             }
             Node nextHop = nextLink.getOtherNode(current);
             current = nextHop;
             if (visited.contains(current)) {
                 break;
             }
             visited.add(current);
         }

         if (bottleneck == Double.MAX_VALUE) {
             return 0.0;
         }
         return bottleneck;
     }

     /**
      * Lấy metrics cho TẤT CẢ host trong hệ thống (không cần tham số đầu vào).
      *
      * @return List<HostMetrics> - danh sách metrics của tất cả host
      */
     public static List<HostMetrics> getAllHostMetrics() {
         return getAllHostMetrics(null);
     }
}