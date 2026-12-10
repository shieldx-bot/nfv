package org.cloudbus.cloudsim.algorithms;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import org.cloudbus.cloudsim.algorithms.getHop_Latenct_full_hosy;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.Collection;
import java.io.IOException;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import org.cloudbus.cloudsim.Host;
import org.cloudbus.cloudsim.Log;
import org.cloudbus.cloudsim.core.CloudSim;
import org.cloudbus.cloudsim.sdn.LogWriter;
import org.cloudbus.cloudsim.sdn.nos.NetworkOperatingSystem;
import org.cloudbus.cloudsim.sdn.physicalcomponents.SDNDatacenter;
import org.cloudbus.cloudsim.sdn.sfc.ServiceFunction;
import org.cloudbus.cloudsim.sdn.sfc.ServiceFunctionForwarder;
import org.cloudbus.cloudsim.sdn.sfc.ServiceFunctionChainPolicy;
import org.cloudbus.cloudsim.sdn.virtualcomponents.SDNVm;

public class input_metrix_prediction_vm {
    public static Map<String, List<Double>> list_bw_vm = new HashMap<>();

    public static Map<String, List<Double>> list_mips_vm = new HashMap<>();
    public static Map<String, List<Double>> list_mips_predicted = new HashMap<>();
    public static Map<String, List<Double>> list_bw_predicted = new HashMap<>();
    private static LogWriter csvLog = null;

    // Threshold for the auto-scaling decision (utilization ratios: 0.7 = 70%)
    private static final double CPU_UTILIZATION_THRESHOLD = 0.60;
    private static final double BW_UTILIZATION_THRESHOLD = 0.60;

    // Detection window: how many consecutive monitoring samples must violate a
    // threshold before a scaling decision is taken (sustained load detection). 
    private static final int REQUIRED_HIGH_SAMPLES = 1;




// USNET
    // topsis: 270231(1.12%) -> 260731(2.03%) -> 244267(3.76%) -> 222473(5.05%) 257982(5.65)
    // issa : 246928(1.09) -> 226681(1.90%) -> 193811(2.91%) -> 187512(4.18%)
    // reactive:  271819(0.005, 5.176, 99.90, 1.06%) -> 242539(0.004,5.177,99.92,1.99%) -> 222909(0.013,5.196,99.75,3.72%) -> 194748(0.161,6.32,97.51,4.64%)  
    // passive: 266275(0.009, 6.13, 99.84, 1.05%) -> 141207(0.168,5.097,96.80,1.41%) -> 140310(0.178,5.013,96.57,2.25%) -> 125154(0.217, 5.075, 95.89, 3.03%) 
    // niknami 144318(0.108, 5.074, 97.91, 0.69%) -> 77691(0.27, 4.971, 94.84, 0.87%) -> 61326(0.272, 4.986, 94.82, 1.14%)  -> 47773(0.274, 4.909, 94.71, 1.48%)
    
    
// NFSNET
    // topsis: 271423(0.006,5.175, 99.88 1.90%) -> 268789(0.007, 5.267, 99.86, 3.42%) -> 254424(6.47%) -> 218382(7.78%)   
    // issa : 269552(1.91%) -> 254500(3.48%) -> 239125(6.39%) -> 208215(8.02%)  
    // reactive:  270808(0.006, 5.175, 99.88, 1.70%) -> 248031(0.004,5.178,99.92,3.34%) -> 213813(0.041, 5.425, 99.24, 5.25%) -> 190974(0.140,5.54,97.52,6.51%)  
    // passive: 268572(0.010, 6.36, 99.83, 1.79%) -> 141169(0.172,5.113,96.74,2.43%) -> 139831(0.181,5.046,96.53,3.88%) -> 126060(0.232, 5.316, 95.80, 5.23%) 
    // niknami 142347(0.108, 5.077, 97.91, 0.69%) -> 88190(0.266, 4.987, 94.93, 1.58%) -> 60360(0.272, 4.987, 94.82, 2.05%)  -> 52055(0.281, 5.47, 95.11, 2.60%)
    
    

    public static double SCALE_OUT_DELAY = 4.0;
    public static String Chienthuat = "chudong-topsis"; // "thudong", "chudong-random", "chudong-topsis", "Niknami"

    public static int count_faul_mips = 0;
    public static int count_faul_bw = 0;
    private static final double PREDICTION_INTERVAL = 10.0;
    private static double lastPredictionTime = 0.0;

    // Cooldown after an action has been executed (minimum interval between two
    // decisions).
    private static final double SCALING_COOLDOWN = 5.0;

    // Scaling state
    public static final Map<Integer, Double> lastScalingTime = new HashMap<>();
    public static final Map<Integer, Integer> consecutiveHighSamples = new HashMap<>();
    public static final Map<Integer, Integer> vmScalingHistory = new HashMap<>();

    // Pending (delayed) scaling actions
    enum ScalingActionType {
        SCALE_OUT
    }

    static class PendingScalingAction {
        final ScalingActionType type;
        final double readyTime;
        final double cpuUtil;
        final double bwUtil;

        PendingScalingAction(ScalingActionType type, double readyTime, double cpuUtil, double bwUtil) {
            this.type = type;
            this.readyTime = readyTime;
            this.cpuUtil = cpuUtil;
            this.bwUtil = bwUtil;
        }
    }

    private static final Map<Integer, PendingScalingAction> pendingActions = new HashMap<>();
    private static final ObjectMapper JSON_MAPPER = new ObjectMapper();
    private static final double PREDICT_API_INTERVAL = 1.0;

    // Called every monitoring interval (NetworkOperatingSystem.updateVmMonitor)
    private static int bestNodeId = -1;
    private static int bestNodeId2 = -1;
    private static int bestNodeId3 = -1;

    private static double bestNodeConfidence = 0.0;
    private static Map<String, Double> bestNodeQValues = null;

    public static int getBestNodeId() {
        return bestNodeId;
    }

    public static int getBestNodeId2() {
        return bestNodeId2;
    }

    public static int getBestNodeId3() {
        return bestNodeId3;
    }

    public static double getBestNodeConfidence() {
        return bestNodeConfidence;
    }

    public static Map<String, Double> getBestNodeQValues() {
        return bestNodeQValues;
    }

    public static void resetBestNode() {
        bestNodeId = -1;
        bestNodeId2 = -1;
        bestNodeId3 = -1;
        bestNodeConfidence = 0.0;
        bestNodeQValues = null;
    }

    public static void setBestNodes(int b1, int b2, int b3, double confidence, Map<Integer, Double> scores) {
        bestNodeId = b1;
        bestNodeId2 = b2;
        bestNodeId3 = b3;
        bestNodeConfidence = confidence;
        if (scores != null) {
            Map<String, Double> qv = new HashMap<>();
            for (Map.Entry<Integer, Double> entry : scores.entrySet()) {
                qv.put(String.valueOf(entry.getKey()), entry.getValue());
            }
            bestNodeQValues = qv;
        } else {
            bestNodeQValues = null;
        }
    }

    public static void append_bw_vm() {
        logWorkloadTimeoutsPerTimestep(); // [BỔ SUNG] ghi CSV workload timeout theo timestep
        processPendingScalingActions();

        Map<String, Integer> vmNameToId = NetworkOperatingSystem.getVmNameToIdMap();
        List<getHop_Latenct_full_hosy.HostMetrics> pathMetrics = getHop_Latenct_full_hosy.getAllHostMetrics(null);
        System.out.println("input_metrix_prediction_vm: pathMetrics size = " + pathMetrics.size());

        // callPredictApi(pathMetrics, null);

        for (Map.Entry<String, Integer> entry : vmNameToId.entrySet()) {
            String vmName = entry.getKey();
            SDNVm vm = (SDNVm) NetworkOperatingSystem.findVmGlobal(entry.getValue());

            if (vm == null) {
                continue;
            }

            Host vmHost = vm.getHost();
            org.cloudbus.cloudsim.sdn.physicalcomponents.Node vmSourceNode = null;
            if (vmHost instanceof org.cloudbus.cloudsim.sdn.physicalcomponents.SDNHost) {
                vmSourceNode = (org.cloudbus.cloudsim.sdn.physicalcomponents.SDNHost) vmHost;
            }
            List<getHop_Latenct_full_hosy.HostMetrics> vmPathMetrics = getHop_Latenct_full_hosy
                    .getAllHostMetrics(vmSourceNode);
            if (Chienthuat == "chudong-topsis") {
                callPredictApi(vmPathMetrics, vm);
            } else if ("Niknami".equalsIgnoreCase(Chienthuat)) {
                niknami.decideAndSetBestNodes(vmPathMetrics, vm);
            }

            double bwRate = getLatestValue(vm.getMonitoringValuesVmBwUtilization().getValues());
            double bwUtilization = vm.getBw() == 0 ? 0.0 : (bwRate / (double) vm.getBw()) / 100.0;
            double mipsUtilization = getLatestValue(vm.getMonitoringValuesVmCPUUtilization().getValues());

            if (bwRate > 0.8) {
                count_faul_bw++;
            } else if (mipsUtilization > 0.8) {
                count_faul_mips++;
            }

            list_bw_vm.computeIfAbsent(vmName, key -> new ArrayList<Double>()).add(bwUtilization);
            list_mips_vm.computeIfAbsent(vmName, key -> new ArrayList<Double>()).add(mipsUtilization);

            if (Chienthuat == "thudong") {
                checkAndScaleVm(vm, mipsUtilization, bwUtilization);
            } else {
                trimVmHistory(vmName);

                if (CloudSim.clock() > 0) {
                    if (csvLog == null) {
                        csvLog = LogWriter.getLogger("vm_metrix_prediction.csv");
                        csvLog.printLine("vm_name,time,bw_utilization,mips_utilization");
                    }
                    csvLog.printLine(vmName + "," + CloudSim.clock() + "," + bwUtilization + "," + mipsUtilization);
                }
            }

        }
        if (Chienthuat == "chudong-random" || Chienthuat == "chudong-topsis") {
            if (CloudSim.clock() % 20 == 0) {
                lastPredictionTime = CloudSim.clock();
                try {
                    LSTMInference.loaddata();
                } catch (Exception e) {
                    Log.printLine("LSTMInference.loaddata() failed: " + e.getMessage());
                }
            }
        }

    }

    private static void callPredictApi(List<getHop_Latenct_full_hosy.HostMetrics> pathMetrics, SDNVm targetVm) {
        int actualSource = targetVm != null ? targetVm.getId() : 0;
        int actualDestination = targetVm != null ? targetVm.getId() : 1;

        try {
            ObjectMapper mapper = JSON_MAPPER;
            ObjectNode root = mapper.createObjectNode();
            ArrayNode hostsArray = mapper.createArrayNode();
            for (getHop_Latenct_full_hosy.HostMetrics m : pathMetrics) {
                ObjectNode hostNode = mapper.createObjectNode();
                hostNode.put("node_id", m.node_id);
                hostNode.put("cpu_free", m.cpu_free);
                hostNode.put("ram_free", m.ram_free);
                hostNode.put("bw_free", m.bw_free);
                hostNode.put("failure_rate", m.failure_rate);
                hostNode.put("latency", m.latency);
                hostNode.put("hops", m.hops < 0 ? 0 : m.hops);
                hostNode.put("queue_length", m.queue_length);
                hostNode.put("expected_wait_time", m.expected_wait_time);
                hostNode.put("timeout_rate", m.timeout_rate < 0 ? 0.0 : m.timeout_rate);
                hostNode.put("active_vnf_count", m.active_vnf_count);
                double predictedUtil = m.predicted_util;
                if (predictedUtil < 0.0 || predictedUtil > 1.0) {
                    predictedUtil = 0.0;
                }
                hostNode.put("predicted_util", predictedUtil);
                hostNode.put("energy_efficiency", m.energy_efficiency);
                hostNode.put("fragmentation", m.fragmentation);
                hostNode.put("path_bottleneck_bw", m.path_bottleneck_bw);
                hostsArray.add(hostNode);
            }
            root.set("hosts", hostsArray);
            ObjectNode vnfRequest = mapper.createObjectNode();
            vnfRequest.put("source", actualSource);
            vnfRequest.put("destination", actualDestination);
            vnfRequest.put("cpu_req", 15.0);
            vnfRequest.put("ram_req", 10.0);
            vnfRequest.put("bw_req", 10.0);
            vnfRequest.put("latency_req", 0.05);
            vnfRequest.put("deadline", 1.5);
            root.set("vnf_request", vnfRequest);
            String jsonBody = root.toString();

            HttpRequest request = HttpRequest.newBuilder()
                    .uri(URI.create("http://localhost:8000/predict"))
                    .header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(jsonBody))
                    .build();
            HttpClient client = HttpClient.newBuilder()
                    .version(HttpClient.Version.HTTP_1_1)
                    .build();
            HttpResponse<String> response = client.send(request, HttpResponse.BodyHandlers.ofString());

            if (response.statusCode() == 200) {
                try {
                    ObjectNode resp = (ObjectNode) mapper.readTree(response.body());
                    bestNodeId = resp.has("selected_node") ? resp.get("selected_node").asInt() : -1;
                    bestNodeConfidence = resp.has("confidence") ? resp.get("confidence").asDouble() : 0.0;

                    Map<String, Double> qValues = new HashMap<>();
                    if (resp.has("q_values") && resp.get("q_values").isObject()) {
                        ObjectNode qv = (ObjectNode) resp.get("q_values");
                        qv.fields().forEachRemaining(entry -> {
                            qValues.put(entry.getKey(), entry.getValue().asDouble());
                        });
                    }
                    bestNodeQValues = qValues;

                    if (resp.has("best_nodes") && resp.get("best_nodes").isArray()) {
                        ArrayNode bestNodes = (ArrayNode) resp.get("best_nodes");
                        bestNodeId = bestNodes.size() > 0 ? bestNodes.get(0).asInt() : -1;
                        bestNodeId2 = bestNodes.size() > 1 ? bestNodes.get(1).asInt() : -1;
                        bestNodeId3 = bestNodes.size() > 2 ? bestNodes.get(2).asInt() : -1;
                    }
                } catch (Exception parseErr) {
                    System.err.println("Failed to parse predict response: " + parseErr.getMessage());
                }
            }
        } catch (Exception e) {
            System.err.println("Failed to call /predict API: " + e.getMessage());
        }
    }

    // ===================== Delayed scaling engine =====================

    private static void processPendingScalingActions() {
        double now = CloudSim.clock();
        Iterator<Map.Entry<Integer, PendingScalingAction>> it = pendingActions.entrySet().iterator();
        while (it.hasNext()) {
            Map.Entry<Integer, PendingScalingAction> entry = it.next();
            PendingScalingAction action = entry.getValue();
            if (action.readyTime > now) {
                continue;
            }
            it.remove();

            Log.printLine(CloudSim.clock() + ": input_metrix_prediction_vm: applying " + action.type
                    + " for VM #" + entry.getKey() + " (decided at t<=" + action.readyTime + ")");
            boolean ok = executeAction(entry.getKey(), action);
            // Luồng thudong trước đây không ghi reactions log -> calculate_mttr.py
            // không có sự kiện phục hồi nào để tính MTTR cho chiến thuật này.
            XGBoostOverloadClassifier.logScaleOutEvent(null, entry.getKey(), ok,
                    "thudong threshold scale-out (cpu=" + String.format("%.2f", action.cpuUtil)
                    + ", bw=" + String.format("%.2f", action.bwUtil) + ")");
            if (ok) {
                rememberScaling(entry.getKey(), now);
            }
        }
    }

    private static boolean executeAction(int vmId, PendingScalingAction action) {
        if (action.type == ScalingActionType.SCALE_OUT) {
            return actions.scaleOutVm(vmId, action.cpuUtil, action.bwUtil, 1);
        }
        return false;
    }

    public static void schedule(int vmId, ScalingActionType type, double delay, double cpuUtil, double bwUtil) {
        pendingActions.put(vmId, new PendingScalingAction(type, CloudSim.clock() + delay, cpuUtil, bwUtil));
    }

    private static NetworkOperatingSystem getNosForVm(SDNVm vm) {
        Host host = vm.getHost();
        if (host == null) {
            return null;
        }
        SDNDatacenter dc = (SDNDatacenter) host.getDatacenter();
        return dc == null ? null : dc.getNOS();
    }

    // Passive reaction: only horizontal scale-out (increase the number of VNF
    // instances).
    private static void checkAndScaleVm(SDNVm vm, double cpuUtil, double bwUtil) {
        if (vm.getHost() == null) {
            return;
        }

        double currentTime = CloudSim.clock();

        // A pending action exists: either it is still in its provisioning delay, or the
        // load reversed while it was pending (in which case the pending action is
        // cancelled).
        PendingScalingAction pending = pendingActions.get(vm.getId());
        if (pending != null) {
            boolean overloaded = cpuUtil > CPU_UTILIZATION_THRESHOLD || bwUtil > BW_UTILIZATION_THRESHOLD;
            if (!overloaded) {
                Log.printLine(CloudSim.clock() + ": input_metrix_prediction_vm: load reversed, cancelling pending "
                        + pending.type + " for VM #" + vm.getId());
                pendingActions.remove(vm.getId());
            } else {
                return; // action still in flight, wait until it is applied
            }
        }

        double lastScaled = lastScalingTime.getOrDefault(vm.getId(), Double.NEGATIVE_INFINITY);
        if (currentTime - lastScaled < SCALING_COOLDOWN) {
            return;
        }

        NetworkOperatingSystem nos = getNosForVm(vm);
        if (nos != null) {
            ServiceFunctionForwarder forwarder = actions.getSfcForwarder(nos);
            if (forwarder != null) {
                SDNVm org = forwarder.getOriginalSF(vm.getId());
                if (org != null && org.getId() != vm.getId()) {
                    return;
                }
            }
        }

        if (cpuUtil > CPU_UTILIZATION_THRESHOLD || bwUtil > BW_UTILIZATION_THRESHOLD) {
            int high = consecutiveHighSamples.getOrDefault(vm.getId(), 0) + 1;
            consecutiveHighSamples.put(vm.getId(), high);
            if (high < REQUIRED_HIGH_SAMPLES) {
                return; // detection window: not sustained yet
            }
            consecutiveHighSamples.remove(vm.getId());

            schedule(vm.getId(), ScalingActionType.SCALE_OUT, SCALE_OUT_DELAY, cpuUtil, bwUtil);
            Log.printLine(CloudSim.clock() + ": input_metrix_prediction_vm: VNF #" + vm.getId()
                    + " sustained high load (cpu=" + String.format("%.2f", cpuUtil) + "), scheduling "
                    + ScalingActionType.SCALE_OUT + " (applies at t=" + (currentTime + SCALE_OUT_DELAY) + ")");
            return;
        }

        consecutiveHighSamples.remove(vm.getId());
    }

    private static void rememberScaling(int vmId, double currentTime) {
        lastScalingTime.put(vmId, currentTime);
        vmScalingHistory.put(vmId, vmScalingHistory.getOrDefault(vmId, 0) + 1);
    }

    public static Map<Integer, Integer> getVmScalingHistory() {
        return vmScalingHistory;
    }

    private static double getLatestValue(List<Double> values) {
        if (values == null || values.isEmpty()) {
            return 0.0;
        }
        return values.get(values.size() - 1);
    }

    private static void trimVmHistory(String vmName) {
        // Chỉ trim khi buffer vượt 200, giữ lại 100 mẫu cuối — đảm bảo XGBoost luôn lấy
        // đủ
        // 50 mẫu và LSTM lấy đủ 30 mẫu. (Trước đây trim khi >50 làm sập buffer về 1-51,
        // khiến window runtime không bao giờ ổn định 50 mẫu như lúc train.)
        List<Double> mipsList = list_mips_vm.get(vmName);
        if (mipsList != null && mipsList.size() > 200) {
            mipsList.subList(0, mipsList.size() - 100).clear();
        }
        List<Double> bwList = list_bw_vm.get(vmName);
        if (bwList != null && bwList.size() > 200) {
            bwList.subList(0, bwList.size() - 100).clear();
        }
    }

    // ================================================================================
    // [BỔ SUNG — chỉ GHI LOG, không can thiệp logic mô phỏng]
    // Ghi CSV số lượng workload bị TIMEOUT theo timestep. Được gọi 1 lần mỗi tick
    // giám sát (từ append_bw_vm). Bộ đếm timeout lũy tiến được đọc qua public getter
    // WorkloadResultWriter.getTimeoutNum() — instance SDNBroker được với tới bằng
    // reflection để KHÔNG phải sửa bất kỳ class nào khác.
    // File: <workingDirectory><experimentName>workload_timeout_per_timestep.csv
    // Cột:  time,cum_timeouts,timeout_in_tick
    // ================================================================================
    private static LogWriter workloadTimeoutLog = null;
    private static long lastWorkloadTimeoutCount = 0;

    public static void logWorkloadTimeoutsPerTimestep() {
        try {
            Object broker = null;
            try {
                broker = CloudSim.getEntity("Broker");
            } catch (Exception ignore) {
                // broker chưa đăng ký — bỏ qua tick này
            }
            if (broker == null) {
                return;
            }
            Field f = broker.getClass().getDeclaredField("workloadId");
            f.setAccessible(true);
            Map<?, ?> parsers = (Map<?, ?>) f.get(broker);
            if (parsers == null) {
                return;
            }
            long cum = 0;
            for (Object wp : parsers.keySet()) {
                Method getResultWriter = wp.getClass().getMethod("getResultWriter");
                Object writer = getResultWriter.invoke(wp);
                if (writer == null) {
                    continue;
                }
                Method getTimeoutNum = writer.getClass().getMethod("getTimeoutNum");
                cum += ((Number) getTimeoutNum.invoke(writer)).longValue();
            }
            if (workloadTimeoutLog == null) {
                workloadTimeoutLog = LogWriter.getLogger("workload_timeout_per_timestep.csv");
                workloadTimeoutLog.printLine("time,cum_timeouts,timeout_in_tick");
            }
            long inTick = cum - lastWorkloadTimeoutCount;
            lastWorkloadTimeoutCount = cum;
            workloadTimeoutLog.printLine(CloudSim.clock() + "," + cum + "," + inTick);
        } catch (Exception e) {
            // log chẩn đoán không được phép làm sập mô phỏng
            System.err.println("[workload-timeout-log] " + e.getMessage());
        }
    }

}
