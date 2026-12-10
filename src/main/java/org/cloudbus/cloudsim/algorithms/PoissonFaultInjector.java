package org.cloudbus.cloudsim.algorithms;

import java.io.BufferedReader;
import java.io.FileReader;
import java.util.*;
import org.cloudbus.cloudsim.Host;
import org.cloudbus.cloudsim.Log;
import org.cloudbus.cloudsim.core.SimEntity;
import org.cloudbus.cloudsim.sdn.nos.NetworkOperatingSystem;
import org.cloudbus.cloudsim.sdn.physicalcomponents.Link;
import org.cloudbus.cloudsim.sdn.physicalcomponents.Node;
import org.cloudbus.cloudsim.sdn.physicalcomponents.PhysicalTopology;
import org.cloudbus.cloudsim.sdn.physicalcomponents.SDNHost;
import org.json.simple.JSONArray;
import org.json.simple.JSONObject;
import org.json.simple.JSONValue;

/**
 * Trình tiêm lỗi ngẫu nhiên theo tiến trình Poisson (Poisson Process Fault Injector).
 * 
 * Toàn bộ đường dẫn topology (vật lý, ảo) và danh sách workload được nhận trực tiếp
 * từ các tham số dòng lệnh (command line arguments), không bắt buộc phải hardcode.
 * 
 * Các đặc tính ngẫu nhiên:
 * 1. Thời gian tiêm (Injection Time): sinh theo phân phối Poisson (khoảng cách giữa các lần tiêm tuân theo Exponential Distribution).
 *    Thời gian kết thúc tiêm tự động xác định từ thời lượng workload truyền vào qua command line.
 * 2. Vị trí tiêm (Target Location): ngẫu nhiên VM, Host hoặc Network Link dựa trên topology vật lý và ảo từ command.
 * 3. Loại lỗi (Fault Type): ngẫu nhiên giữa Configuration Fault (VM), Host Gradual Fault (Host), và Network Link Fault (Link).
 * 4. Mức độ ảnh hưởng (Severity / Degradation / Latency): sinh ngẫu nhiên trong khoảng tham số hợp lý.
 */
public class PoissonFaultInjector {

    // Đường dẫn dự phòng (fallback chỉ khi command không truyền)
    public static final String FALLBACK_PHYSICAL_TOPOLOGY = "./lavp_topology/physical-usnet.json";
    public static final String FALLBACK_VIRTUAL_TOPOLOGY  = "./lavp_topology/virtualv2/virtual-sfc-3vnf.json";

    // Tham số mặc định cho phân phối Poisson và mô phỏng
    public static final double DEFAULT_LAMBDA           = 0.01;   // Rate lambda (trung bình 1 lỗi mỗi 100 giây)
    public static final double DEFAULT_MIN_START_TIME   = 30.0;   // Bắt đầu tiêm lỗi sau 30s để hệ thống ổn định
    public static final double DEFAULT_FALLBACK_END_TIME= 480.0;  // Mặc định kết thúc nếu không đọc được workload
    public static final double DEFAULT_MIN_INTERVAL     = 20.0;   // Khoảng cách tối thiểu giữa 2 lần tiêm liên tiếp
    public static final double DEFAULT_MIN_DURATION     = 25.0;   // Thời lượng tối thiểu của 1 kịch bản lỗi
    public static final double DEFAULT_MAX_DURATION     = 55.0;   // Thời lượng tối đa của 1 kịch bản lỗi

    public enum FaultType {
        CONFIGURATION_FAULT,
        HOST_GRADUAL_FAULT,
        NETWORK_LINK_FAULT
    }

    public static class LinkCandidate {
        public final int sourceHostId;
        public final int targetNodeId;

        public LinkCandidate(int sourceHostId, int targetNodeId) {
            this.sourceHostId = sourceHostId;
            this.targetNodeId = targetNodeId;
        }

        @Override
        public String toString() {
            return "Host#" + sourceHostId + " <-> Node#" + targetNodeId;
        }
    }

    /**
     * Nhận đầy đủ tham số từ command line: nos, physical topology, virtual topology, và workloads.
     */
    public static List<SimEntity> injectFaults(
            NetworkOperatingSystem nos,
            String physicalTopologyFile,
            String virtualTopologyFile,
            List<String> workloadFiles) {

        double calculatedEndTime = determineMaxSimulationTime(workloadFiles);

        return injectFaults(
                nos,
                physicalTopologyFile,
                virtualTopologyFile,
                DEFAULT_LAMBDA,
                DEFAULT_MIN_START_TIME,
                calculatedEndTime,
                new Random()
        );
    }

    /**
     * Nhận tham số physical và virtual topology từ command line.
     */
    public static List<SimEntity> injectFaults(
            NetworkOperatingSystem nos,
            String physicalTopologyFile,
            String virtualTopologyFile) {
        return injectFaults(nos, physicalTopologyFile, virtualTopologyFile, Collections.emptyList());
    }

    /**
     * Tiêm lỗi mặc định với NOS hiện tại.
     */
    public static List<SimEntity> injectFaults(NetworkOperatingSystem nos) {
        return injectFaults(nos, FALLBACK_PHYSICAL_TOPOLOGY, FALLBACK_VIRTUAL_TOPOLOGY);
    }

    /**
     * Hàm tiêm lỗi Poisson toàn diện với các cấu hình linh hoạt.
     */
    public static List<SimEntity> injectFaults(
            NetworkOperatingSystem nos,
            String physicalTopologyFile,
            String virtualTopologyFile,
            double lambda,
            double minStartTime,
            double maxEndTime,
            Random rand) {

        List<SimEntity> createdScenarios = new ArrayList<>();

        String physFile = (physicalTopologyFile != null && !physicalTopologyFile.trim().isEmpty())
                ? physicalTopologyFile : FALLBACK_PHYSICAL_TOPOLOGY;
        String virtFile = (virtualTopologyFile != null && !virtualTopologyFile.trim().isEmpty())
                ? virtualTopologyFile : FALLBACK_VIRTUAL_TOPOLOGY;

        Log.printLine("================================================================================");
        Log.printLine("[PoissonFaultInjector] KHỞI TẠO TIÊM LỖI PHÂN PHỐI POISSON (DỰA TRÊN COMMAND)");
        Log.printLine("  Physical Topology (Command): " + physFile);
        Log.printLine("  Virtual Topology  (Command): " + virtFile);
        Log.printLine(String.format("  Poisson Lambda             : %.4f (Mean interval ~ %.1fs)", lambda, (1.0 / lambda)));
        Log.printLine(String.format("  Simulation Window          : [%.1fs -> %.1fs]", minStartTime, maxEndTime));
        Log.printLine("================================================================================");

        // 1. Khám phá các vị trí tiêm tiềm năng từ topology truyền qua command
        List<Integer> candidateVmIds = discoverCandidateVmIds(virtFile);
        List<Integer> candidateHostIds = discoverCandidateHostIds(nos, physFile);
        List<LinkCandidate> candidateLinks = discoverCandidateLinks(nos, physFile);

        Log.printLine(String.format(
                "[PoissonFaultInjector] Discovered targets -> VMs: %d, Hosts: %d, Links: %d",
                candidateVmIds.size(), candidateHostIds.size(), candidateLinks.size()));

        if (candidateVmIds.isEmpty() && candidateHostIds.isEmpty() && candidateLinks.isEmpty()) {
            Log.printLine("[PoissonFaultInjector] WARNING: Không tìm thấy target nào để tiêm lỗi!");
            return createdScenarios;
        }

        // 2. Sinh các thời điểm tiêm theo Poisson Process (Exponential inter-arrival times)
        double currentTime = minStartTime;
        int faultIndex = 1;
        Map<Integer, Double> hostBusyUntil = new HashMap<>();
        Map<Integer, Double> vmBusyUntil = new HashMap<>();
        Map<String, Double> linkBusyUntil = new HashMap<>();

        while (currentTime < maxEndTime) {
            // Delta t ~ Exponential(lambda): Delta t = -ln(U) / lambda
            double u = rand.nextDouble();
            while (u <= 0.0) {
                u = rand.nextDouble();
            }
            double interArrival = -Math.log(u) / lambda;
            if (interArrival < DEFAULT_MIN_INTERVAL) {
                interArrival = DEFAULT_MIN_INTERVAL;
            }

            currentTime += interArrival;
            if (currentTime > maxEndTime - DEFAULT_MIN_DURATION) {
                break;
            }

            // Thời lượng lỗi ngẫu nhiên trong [DEFAULT_MIN_DURATION, DEFAULT_MAX_DURATION]
            double duration = DEFAULT_MIN_DURATION + rand.nextDouble() * (DEFAULT_MAX_DURATION - DEFAULT_MIN_DURATION);
            double faultStartTime = Math.round(currentTime * 10.0) / 10.0;
            double faultEndTime = Math.min(Math.round((faultStartTime + duration) * 10.0) / 10.0, maxEndTime);
            int faultSteps = 20 + rand.nextInt(31); // 20 đến 50 bước
            double noiseLevel = Math.round(rand.nextDouble() * 0.05 * 1000.0) / 1000.0; // 0.00 đến 0.05

            // Lựa chọn ngẫu nhiên loại lỗi dựa trên target có sẵn
            List<FaultType> availableTypes = new ArrayList<>();
            if (!candidateVmIds.isEmpty()) availableTypes.add(FaultType.CONFIGURATION_FAULT);
            if (!candidateHostIds.isEmpty()) availableTypes.add(FaultType.HOST_GRADUAL_FAULT);
            if (!candidateLinks.isEmpty()) availableTypes.add(FaultType.NETWORK_LINK_FAULT);

            if (availableTypes.isEmpty()) break;

            FaultType selectedType = availableTypes.get(rand.nextInt(availableTypes.size()));

            switch (selectedType) {
                case CONFIGURATION_FAULT: {
                    int targetVmId = pickBestCandidate(candidateVmIds, vmBusyUntil, faultStartTime, rand);
                    vmBusyUntil.put(targetVmId, faultEndTime);
                    // Severity ngẫu nhiên từ 0.50 đến 0.85
                    double severity = Math.round((0.50 + rand.nextDouble() * 0.35) * 100.0) / 100.0;

                    ConfigurationFaultScenario configFault = new ConfigurationFaultScenario(
                            "PoissonConfigFault-#F" + faultIndex + "-VM" + targetVmId,
                            targetVmId,
                            faultStartTime,
                            faultEndTime,
                            faultSteps,
                            severity,
                            noiseLevel,
                            (vmId, sev, time) -> XGBoostOverloadClassifier.reactToConfigurationFault(vmId, sev)
                    );
                    createdScenarios.add(configFault);

                    Log.printLine(String.format(
                            "[PoissonFaultInjector] [#%d] CONFIG FAULT scheduled: Target=VM#%d, Time=[%.1f -> %.1f] (dur=%.1fs, steps=%d), Severity=%.2f, Noise=%.3f",
                            faultIndex, targetVmId, faultStartTime, faultEndTime, (faultEndTime - faultStartTime), faultSteps, severity, noiseLevel));
                    break;
                }

                case HOST_GRADUAL_FAULT: {
                    int targetHostId = pickBestCandidate(candidateHostIds, hostBusyUntil, faultStartTime, rand);
                    hostBusyUntil.put(targetHostId, faultEndTime);
                    // Degradation ngẫu nhiên từ 0.50 đến 0.80
                    double degradation = Math.round((0.50 + rand.nextDouble() * 0.30) * 100.0) / 100.0;

                    HostGradualFaultScenario hostFault = new HostGradualFaultScenario(
                            "PoissonHostFault-#F" + faultIndex + "-Host" + targetHostId,
                            targetHostId,
                            faultStartTime,
                            faultEndTime,
                            faultSteps,
                            degradation,
                            noiseLevel,
                            (hostId, deg, time) -> XGBoostOverloadClassifier.reactToHostFault(hostId, deg)
                    );
                    createdScenarios.add(hostFault);

                    Log.printLine(String.format(
                            "[PoissonFaultInjector] [#%d] HOST GRADUAL FAULT scheduled: Target=Host#%d, Time=[%.1f -> %.1f] (dur=%.1fs, steps=%d), Degradation=%.2f, Noise=%.3f",
                            faultIndex, targetHostId, faultStartTime, faultEndTime, (faultEndTime - faultStartTime), faultSteps, degradation, noiseLevel));
                    break;
                }

                case NETWORK_LINK_FAULT: {
                    LinkCandidate targetLink = pickBestLinkCandidate(candidateLinks, linkBusyUntil, faultStartTime, rand);
                    linkBusyUntil.put(targetLink.toString(), faultEndTime);
                    // Degradation băng thông ngẫu nhiên từ 0.40 đến 0.75
                    double degradation = Math.round((0.40 + rand.nextDouble() * 0.35) * 100.0) / 100.0;
                    // Tăng độ trễ ngẫu nhiên từ 5.0ms đến 25.0ms
                    double latencyIncrease = Math.round((5.0 + rand.nextDouble() * 20.0) * 10.0) / 10.0;
                    int linkSteps = 5 + rand.nextInt(11); // 5 đến 15 bước

                    NetworkLinkFaultScenario linkFault = new NetworkLinkFaultScenario(
                            "PoissonLinkFault-#F" + faultIndex + "-H" + targetLink.sourceHostId + "toN" + targetLink.targetNodeId,
                            targetLink.sourceHostId,
                            targetLink.targetNodeId,
                            faultStartTime,
                            faultEndTime,
                            linkSteps,
                            degradation,
                            latencyIncrease,
                            noiseLevel,
                            null
                    );
                    createdScenarios.add(linkFault);

                    Log.printLine(String.format(
                            "[PoissonFaultInjector] [#%d] NETWORK LINK FAULT scheduled: Target=(%s), Time=[%.1f -> %.1f] (dur=%.1fs, steps=%d), Deg=%.2f, LatencyInc=+%.1fms, Noise=%.3f",
                            faultIndex, targetLink, faultStartTime, faultEndTime, (faultEndTime - faultStartTime), linkSteps, degradation, latencyIncrease, noiseLevel));
                    break;
                }
            }

            faultIndex++;
        }

        Log.printLine("================================================================================");
        Log.printLine(String.format("[PoissonFaultInjector] ĐÃ KHỞI TẠO TỔNG CỘNG %d KỊCH BẢN TIÊM LỖI POISSON.", createdScenarios.size()));
        Log.printLine("================================================================================");

        return createdScenarios;
    }

    /**
     * Khám phá danh sách VM ID từ topology ảo nhận từ command line.
     */
    private static List<Integer> discoverCandidateVmIds(String virtualTopologyFile) {
        List<Integer> vmIds = new ArrayList<>();
        try (FileReader reader = new FileReader(virtualTopologyFile)) {
            JSONObject doc = (JSONObject) JSONValue.parse(reader);
            if (doc != null && doc.containsKey("nodes")) {
                JSONArray nodes = (JSONArray) doc.get("nodes");
                int currentVmId = 0;
                for (Object item : nodes) {
                    if (item instanceof JSONObject) {
                        JSONObject node = (JSONObject) item;
                        String type = (String) node.get("type");
                        if (type != null && (type.equalsIgnoreCase("vm") || type.equalsIgnoreCase("middlebox"))) {
                            vmIds.add(currentVmId++);
                        }
                    }
                }
            }
        } catch (Exception e) {
            Log.printLine("[PoissonFaultInjector] Lưu ý khi đọc Virtual Topology (" + virtualTopologyFile + "): " + e.getMessage());
        }

        if (vmIds.isEmpty()) {
            for (int i = 0; i < 5; i++) {
                vmIds.add(i);
            }
        }
        return vmIds;
    }

    /**
     * Khám phá danh sách Host ID từ runtime NOS hoặc physical topology nhận từ command line.
     */
    private static List<Integer> discoverCandidateHostIds(NetworkOperatingSystem nos, String physicalTopologyFile) {
        List<Integer> hostIds = new ArrayList<>();

        if (nos != null && nos.getHostList() != null && !nos.getHostList().isEmpty()) {
            for (Host host : nos.getHostList()) {
                if (host instanceof SDNHost) {
                    hostIds.add(host.getId());
                }
            }
        }

        // Dự phòng nếu NOS chưa có hoặc rỗng: đọc từ file JSON nhận từ command line
        if (hostIds.isEmpty()) {
            try (FileReader reader = new FileReader(physicalTopologyFile)) {
                JSONObject doc = (JSONObject) JSONValue.parse(reader);
                if (doc != null && doc.containsKey("nodes")) {
                    JSONArray nodes = (JSONArray) doc.get("nodes");
                    int switchCount = 0;
                    int hostCount = 0;
                    for (Object item : nodes) {
                        if (item instanceof JSONObject) {
                            JSONObject node = (JSONObject) item;
                            String type = (String) node.get("type");
                            if (type != null && type.equalsIgnoreCase("host")) {
                                hostCount++;
                            } else {
                                switchCount++;
                            }
                        }
                    }
                    for (int i = 0; i < hostCount; i++) {
                        hostIds.add(switchCount + i);
                    }
                }
            } catch (Exception e) {
                Log.printLine("[PoissonFaultInjector] Lưu ý khi đọc Physical Topology (" + physicalTopologyFile + "): " + e.getMessage());
            }
        }

        return hostIds;
    }

    /**
     * Khám phá danh sách các cặp (Host, Node kề) có kết nối mạng trực tiếp.
     */
    private static List<LinkCandidate> discoverCandidateLinks(NetworkOperatingSystem nos, String physicalTopologyFile) {
        List<LinkCandidate> linkCandidates = new ArrayList<>();

        if (nos != null && nos.getHostList() != null && nos.getPhysicalTopology() != null) {
            PhysicalTopology topology = nos.getPhysicalTopology();
            Collection<Node> allNodes = topology.getAllNodes();

            for (Host h : nos.getHostList()) {
                if (h instanceof SDNHost) {
                    SDNHost host = (SDNHost) h;
                    for (Node targetNode : allNodes) {
                        if (targetNode.getAddress() != host.getAddress()) {
                            Link link = host.getLinkTo(targetNode);
                            if (link != null) {
                                linkCandidates.add(new LinkCandidate(host.getId(), targetNode.getAddress()));
                            }
                        }
                    }
                }
            }
        }

        return linkCandidates;
    }

    /**
     * Xác định thời lượng tối đa của mô phỏng dựa trên thời điểm kết thúc của file workload.
     */
    private static double determineMaxSimulationTime(List<String> workloadFiles) {
        double maxTime = 0.0;
        if (workloadFiles != null) {
            for (String file : workloadFiles) {
                if (file == null || file.trim().isEmpty()) continue;
                try (BufferedReader br = new BufferedReader(new FileReader(file))) {
                    String line;
                    String lastLine = null;
                    while ((line = br.readLine()) != null) {
                        line = line.trim();
                        if (!line.isEmpty()) {
                            lastLine = line;
                        }
                    }
                    if (lastLine != null) {
                        String[] parts = lastLine.split(",");
                        if (parts.length > 0) {
                            double time = Double.parseDouble(parts[0].trim());
                            if (time > maxTime) {
                                maxTime = time;
                            }
                        }
                    }
                } catch (Exception ignored) {
                }
            }
        }

        if (maxTime > 60.0) {
            // Giữ biên lề an toàn trước khi workload kết thúc
            return Math.min(maxTime * 0.95, maxTime - 15.0);
        }

        return DEFAULT_FALLBACK_END_TIME;
    }

    private static int pickBestCandidate(List<Integer> candidates, Map<Integer, Double> busyMap, double startTime, Random rand) {
        List<Integer> freeCandidates = new ArrayList<>();
        for (int id : candidates) {
            if (busyMap.getOrDefault(id, 0.0) <= startTime) {
                freeCandidates.add(id);
            }
        }
        if (!freeCandidates.isEmpty()) {
            return freeCandidates.get(rand.nextInt(freeCandidates.size()));
        }
        int bestId = candidates.get(0);
        double minBusy = busyMap.getOrDefault(bestId, 0.0);
        for (int id : candidates) {
            double busy = busyMap.getOrDefault(id, 0.0);
            if (busy < minBusy) {
                minBusy = busy;
                bestId = id;
            }
        }
        return bestId;
    }

    private static LinkCandidate pickBestLinkCandidate(List<LinkCandidate> candidates, Map<String, Double> busyMap, double startTime, Random rand) {
        List<LinkCandidate> freeCandidates = new ArrayList<>();
        for (LinkCandidate link : candidates) {
            if (busyMap.getOrDefault(link.toString(), 0.0) <= startTime) {
                freeCandidates.add(link);
            }
        }
        if (!freeCandidates.isEmpty()) {
            return freeCandidates.get(rand.nextInt(freeCandidates.size()));
        }
        LinkCandidate best = candidates.get(0);
        double minBusy = busyMap.getOrDefault(best.toString(), 0.0);
        for (LinkCandidate link : candidates) {
            double busy = busyMap.getOrDefault(link.toString(), 0.0);
            if (busy < minBusy) {
                minBusy = busy;
                best = link;
            }
        }
        return best;
    }
}
