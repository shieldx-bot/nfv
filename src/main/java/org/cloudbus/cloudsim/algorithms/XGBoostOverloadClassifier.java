package org.cloudbus.cloudsim.algorithms;

import ml.dmlc.xgboost4j.java.Booster;
import ml.dmlc.xgboost4j.java.DMatrix;
import ml.dmlc.xgboost4j.java.util.BigDenseMatrix;
import ml.dmlc.xgboost4j.java.XGBoost;
import ml.dmlc.xgboost4j.java.XGBoostError;

import org.cloudbus.cloudsim.Host;
import org.cloudbus.cloudsim.Log;
import org.cloudbus.cloudsim.Vm;
import org.cloudbus.cloudsim.algorithms.input_metrix_prediction_vm.ScalingActionType;
import org.cloudbus.cloudsim.core.CloudSim;
import org.cloudbus.cloudsim.sdn.LogWriter;
import org.cloudbus.cloudsim.sdn.monitor.MonitoringValues;
import org.cloudbus.cloudsim.sdn.nos.NetworkOperatingSystem;
import org.cloudbus.cloudsim.sdn.physicalcomponents.SDNDatacenter;
import org.cloudbus.cloudsim.sdn.physicalcomponents.SDNHost;
import org.cloudbus.cloudsim.sdn.sfc.ServiceFunction;
import org.cloudbus.cloudsim.sdn.sfc.ServiceFunctionChainPolicy;
import org.cloudbus.cloudsim.sdn.sfc.ServiceFunctionForwarder;
import org.cloudbus.cloudsim.sdn.virtualcomponents.SDNVm;

import java.io.*;
import java.lang.reflect.Field;
import java.nio.file.*;
import java.util.*;

  
public class XGBoostOverloadClassifier {
    
    // ==================== CẤU HÌNH (KHỚP PYTHON) ====================
    private static final String MODEL_PATH = System.getProperty("user.dir") + File.separator + "src" + File.separator + "main" + File.separator + "java" + File.separator + "org" + File.separator + "cloudbus" + File.separator + "cloudsim" + File.separator + "algorithms" + File.separator + "xgboost_mips_overload_model(2).json";
                 
     
    private static final double MIPS_THRESHOLD = 0.6;
    private static final int SAMPLING_RATE = 5;
    // Số lượng features
    private static final int NUM_FEATURES = 11;
    
    private static final String[] FEATURE_NAMES = {
        "mean", "std", "min", "max", "median", "skew", "kurtosis",
        "spectral_centroid", "spectral_bandwidth", "overload_ratio", "overload_count"
    };
    
    private Booster model;
     
     
    public XGBoostOverloadClassifier(String modelPath) {
        loadModel(modelPath);
    }
    
    private static volatile XGBoostOverloadClassifier instance;
    
    public static XGBoostOverloadClassifier getInstance() {
        if (instance == null) {
            synchronized (XGBoostOverloadClassifier.class) {
                if (instance == null) {
                    instance = new XGBoostOverloadClassifier(MODEL_PATH);
                }
            }
        }
        return instance;
    } 

     
     
    private void loadModel(String modelPath) {
        try {
            File modelFile = new File(modelPath);
            if (!modelFile.exists()) {
                throw new IllegalStateException("❌ Không tìm thấy XGBoost model: " + modelFile.getAbsolutePath());
            }
            
            model = XGBoost.loadModel(modelPath);
            System.out.println("✅ XGBoost Model loaded: " + modelPath);
            
        } catch (XGBoostError e) {
            throw new IllegalStateException("❌ Lỗi load XGBoost model: " + e.getMessage(), e);
        }
    }
     
    private float[] computeFeatures(float[] window, int samplingRate, double threshold) {
        int n = window.length;
        float[] features = new float[NUM_FEATURES];
        
        // 1. Mean
        float mean = 0;
        for (float v : window) {
            mean += v;
        }
        mean /= n;
        
        // 2. Std (numpy.std - population std)
        float sumSquaredDiff = 0;
        for (float v : window) {
            sumSquaredDiff += (v - mean) * (v - mean);
        }
        float std = (float) Math.sqrt(sumSquaredDiff / n);  // Chia cho n (không phải n-1)
        
        // 3. Min
        float min = Float.MAX_VALUE;
        for (float v : window) {
            min = Math.min(min, v);
        }
        
        // 4. Max (Float.MIN_VALUE là số dương nhỏ nhất => dùng -Float.MAX_VALUE)
        float max = -Float.MAX_VALUE;
        for (float v : window) {
            max = Math.max(max, v);
        }
        
        // 5. Median (numpy.median)
        float[] sorted = window.clone();
        Arrays.sort(sorted);
        float median;
        if (n % 2 == 0) {
            median = (sorted[n/2 - 1] + sorted[n/2]) / 2.0f;
        } else {
            median = sorted[n/2];
        }
        
        // 6. Skewness (scipy.stats.skew - không bias-corrected; std=0 -> NaN khớp scipy)
        // LƯU Ý: khởi tạo = 0 (KHÔNG phải NaN) rồi mới +=, nếu không NaN+..=NaN đè hết
        float skew = 0;
        if (std > 0) {
            for (float v : window) {
                skew += Math.pow((v - mean) / std, 3);
            }
            skew /= n;
        } else {
            skew = Float.NaN;
        }
        
        // 7. Kurtosis (scipy.stats.kurtosis - excess; std=0 -> NaN khớp scipy)
        float kurt = 0;
        if (std > 0) {
            for (float v : window) {
                kurt += Math.pow((v - mean) / std, 4);
            }
            kurt = (kurt / n) - 3;
        } else {
            kurt = Float.NaN;
        }
        
        // ---- Đặc trưng tần số (FFT - khớp scipy.fft) ----
        float[] fftResult = computeFFTFeatures(window, samplingRate);
        float spectralCentroid = fftResult[0];
        float spectralBandwidth = fftResult[1];
        
        // ---- Đặc trưng quá tải ----
        int overloadCount = 0;
        for (float v : window) {
            if (v > threshold) {
                overloadCount++;
            }
        }
        float overloadRatio = (float) overloadCount / n;
        
        features[0] = mean;
        features[1] = std;
        features[2] = min;
        features[3] = max;
        features[4] = median;
        features[5] = skew;
        features[6] = kurt;
        features[7] = spectralCentroid;
        features[8] = spectralBandwidth;
        features[9] = overloadRatio;
        features[10] = overloadCount;
        
        return features;
    }
    
   
    private float[] computeFFTFeatures(float[] window, int samplingRate) {
        int n = window.length;
        
        int halfN;
        if (n % 2 == 0) {
            halfN = n / 2;
        } else {
            halfN = (n - 1) / 2;
        }
        
        float[] fftVals = new float[halfN];
        float[] freqs = new float[halfN];
        double dt = 1.0 / samplingRate;
        
        for (int k = 0; k < halfN; k++) {
            double real = 0.0;
            double imag = 0.0;
            for (int j = 0; j < n; j++) {
                double angle = -2.0 * Math.PI * k * j / n;
                real += window[j] * Math.cos(angle);
                imag += window[j] * Math.sin(angle);
            }
            // np.abs(fft(window))[k]
            fftVals[k] = (float) Math.sqrt(real * real + imag * imag);
            // scipy.fft.fftfreq: f = k / (n * dt) = k * samplingRate / n
            freqs[k] = (float) (k / (n * dt));
        }
        
        float spectralCentroid = 0;
        float totalMagnitude = 0;
        for (int i = 0; i < fftVals.length; i++) {
            spectralCentroid += freqs[i] * fftVals[i];
            totalMagnitude += fftVals[i];
        }
        
        if (totalMagnitude > 0) {
            spectralCentroid = spectralCentroid / totalMagnitude;
        }
        
        float spectralBandwidth = 0;
        float sumSquaredBandwidth = 0;
        for (int i = 0; i < fftVals.length; i++) {
            sumSquaredBandwidth += Math.pow(freqs[i] - spectralCentroid, 2) * fftVals[i];
        }
        
        if (totalMagnitude > 0) {
            spectralBandwidth = (float) Math.sqrt(sumSquaredBandwidth / totalMagnitude);
        }
        
        return new float[]{spectralCentroid, spectralBandwidth};
    }
    
  
     
     public void exportToCSV(float[] result, String filename, String vmName, double simTime) {
        if (result == null || result.length == 0) {
            System.err.println("❌ Lỗi export: kết quả rỗng/null");
            return;
        }
        File file = new File(filename);
        // Tạo thư mục cha nếu chưa tồn tại (tránh FileNotFoundException nuốt lỗi âm thầm)
        File parent = file.getParentFile();
        if (parent != null && !parent.exists() && !parent.mkdirs()) {
            System.err.println("❌ Lỗi export: không tạo được thư mục " + parent.getAbsolutePath());
            return;
        }
        boolean append = file.exists() && file.length() > 0;

        try (PrintWriter writer = new PrintWriter(new FileWriter(file, true))) {
            if (!append) {
                writer.println("vm_name,time,window,probability,binary_class,status");
            }
            
            for (int i = 0; i < result.length; i++) {
                float prob = result[i];
                // Xử lý NaN: coi như chưa đủ dữ liệu -> NORMAL, tránh nhảy vào nhánh > 0.5
                int bin = (!Float.isNaN(prob) && prob > 0.5f) ? 1 : 0;
                String status = bin == 1 ? "OVERLOAD" : "NORMAL";
                writer.printf("%s,%.2f,%d,%.6f,%d,%s%n",
                    vmName, simTime, i, prob, bin, status);
            }
            
            
        } catch (IOException e) {
            System.err.println("❌ Lỗi export: " + e.getMessage());
        }
    }
    public static float[] predictXGBoost(float[] features) {
        XGBoostOverloadClassifier classifier = getInstance();
        Path tmp = null;
        try {
            // LƯU Ý: xgboost4j 1.6.2 — DMatrix(BigDenseMatrix) cho kết quả predict SAI (saturated ~0.9999)
            // vì orientation dữ liệu bị lệch. Đường an toàn: ghi features ra CSV tạm rồi load.
            // Chỉ chạy 1 lần/30s/VM nên chi phí không đáng kể.
            tmp = Files.createTempFile("xgb_shieldx", ".csv");
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < features.length; i++) {
                if (Float.isNaN(features[i])) sb.append("NaN");
                else sb.append(features[i]);
                if (i < features.length - 1) sb.append(',');
            }
            Files.write(tmp, sb.toString().getBytes("UTF-8"));
            DMatrix dMatrix = new DMatrix(tmp.toString() + "?format=csv&label_column=-1");
            float[][] result = classifier.model.predict(dMatrix);
            // System.out.println("XGBoost prediction: " + Arrays.toString(result[0]));
            return result[0];
        } catch (IOException | XGBoostError e) {
            throw new IllegalStateException("Loi predict XGBoost: " + e.getMessage(), e);
        } finally {
            try { if (tmp != null) Files.deleteIfExists(tmp); } catch (IOException ignored) { }
        }
    }

    /**
     * Nhan 1 cua so du lieu thuc te (thang 0-100, cung scale voi du lieu train),
     * tinh features roi predict XGBoost. Dung cho runtime thay vi LSTM predictions.
     */
    public static float[] predictXGBoostFromWindow(float[] window) {
        XGBoostOverloadClassifier classifier = getInstance();
        float[] features = classifier.computeFeatures(window, SAMPLING_RATE, (float) MIPS_THRESHOLD);
        return predictXGBoost(features);
    }

    // ==================== PHẢN ỨNG SAU KHI PHÁT HIỆN OVERLOAD ====================
    //
    // Tái sử dụng cơ chế phản ứng đã xây dựng trong actions.java
    //   - Co giãn ngang: actions.scaleOutVm (nhân bản ServiceFunction → tăng số lượng VNF)
    // KHÔNG sửa bất kỳ hàm nào trong actions.java - chỉ gọi hàm.
    // KHÔNG co giãn dọc (scaleUp/scaleDown), KHÔNG di trú VM - chỉ tăng số lượng VNF.

    /** Xác suất overload coi là đã "phát hiện lỗi" (khớp binary class của exportToCSV). */
    public static final double OVERLOAD_PROBABILITY_THRESHOLD = 0.6;
    /** Khoảng thời gian tối thiểu (giây mô phỏng) giữa hai phản ứng trên cùng một VM. */
    public static final double REACTION_COOLDOWN = 5.0;


    /** Ngưỡng utilization CPU/BW dùng cho phản ứng (tỉ lệ 0-1, chỉ để ghi log). */
    public static final double REACTION_CPU_THRESHOLD = 0.6;
    public static final double REACTION_BW_THRESHOLD = 0.6;

  
    public static final int SCALE_OUT_BATCH = 1;
 
    /** Độ trễ xác nhận trước khi scale-out (1 chu kỳ mô phỏng). */
    private static final double PENDING_SCALE_DELAY = 1.0;

    /** Cửa sổ quan sát sau khi scale-out (giây). */
    public static final double OBSERVATION_WINDOW = 2;

    /** Lần phản ứng gần nhất theo vmId (giây mô phỏng). */
    private static final Map<Integer, Double> lastReactionTime = new HashMap<>();

    /** Số lần phản ứng theo loại hành động (thống kê). */
    private static final Map<String, Integer> reactionCounters = new LinkedHashMap<>();

    /** Các VM đang chờ scale-out sau 1 chu kỳ xác nhận. */
    static class PendingScaleOut {
        final int vmId;
        final double readyTime;
        final float prob;
        final double cpuUtil;
        final double bwUtil;
        PendingScaleOut(int vmId, double readyTime, float prob, double cpuUtil, double bwUtil) {
            this.vmId = vmId; this.readyTime = readyTime; this.prob = prob;
            this.cpuUtil = cpuUtil; this.bwUtil = bwUtil;
        }
    }
    private static final Map<Integer, PendingScaleOut> pendingScaleOuts = new HashMap<>();

    /** Các VM đang trong cửa sổ quan sát sau scale-out: vmId -> thời điểm kết thúc. */
    private static final Map<Integer, Double> observationEndTime = new HashMap<>();

    private static LogWriter reactionLog = null;

    private static synchronized LogWriter getReactionLog() {
        if (reactionLog == null) {
            reactionLog = LogWriter.getLogger("xgboost_reactions.csv");
            reactionLog.printLine("vm_name,vm_id,time,probability,action,success,note");
        }
        return reactionLog;
    }

    private static void countReaction(String action) {
        reactionCounters.put(action, reactionCounters.getOrDefault(action, 0) + 1);
    }

    /** Trả về bảng thống kê số lần phản ứng theo loại (dùng để in kết quả thí nghiệm). */
    public static synchronized Map<String, Integer> getReactionCounters() {
        return new LinkedHashMap<>(reactionCounters);
    }

    private static void logReaction(String vmName, int vmId, double time, float prob,
                                    String action, boolean success, String note) {
        LogWriter log = getReactionLog();
        log.printLine(String.format("%s,%d,%.2f,%.6f,%s,%s,%s",
                vmName, vmId, time, prob, action, success, note));
    }

    /**
     * Ghi 1 sự kiện TIÊM LỖI (fault onset) vào xgboost_reactions.csv để
     * calculate_mttr.py ghép cặp fault -> recovery khi tính MTTR cho mọi chiến thuật
     * (thudong, chudong-random, chudong-topsis). Gọi 1 lần tại bước tiêm đầu tiên.
     *
     * @param faultType "CONFIG", "HOST" hoặc "LINK" (action ghi ra là FAULT_CONFIG/FAULT_HOST/FAULT_LINK)
     * @param note      mô tả thêm (maxSeverity, tên host, ...)
     */
    public static synchronized void logFaultEvent(String vmName, int vmId, String faultType, String note) {
        logReaction(vmName, vmId, CloudSim.clock(), 0f, "FAULT_" + faultType, true, note);
    }

    /**
     * Ghi 1 sự kiện SCALE_OUT vào xgboost_reactions.csv. Dùng cho luồng phản ứng
     * thudong trong input_metrix_prediction_vm (trước đây luồng này không được log
     * nên không có sự kiện phục hồi nào để tính MTTR).
     */
    public static synchronized void logScaleOutEvent(String vmName, int vmId, boolean ok, String note) {
        if (vmName == null || vmName.isEmpty()) {
            vmName = findVmName(vmId);
        }
        logReaction(vmName, vmId, CloudSim.clock(), 0f, "SCALE_OUT", ok, note);
    }

    private static String findVmName(int vmId) {
        Map<String, Integer> map = NetworkOperatingSystem.getVmNameToIdMap();
        if (map != null) {
            for (Map.Entry<String, Integer> e : map.entrySet()) {
                if (e.getValue() != null && e.getValue() == vmId) {
                    return e.getKey();
                }
            }
        }
        return "vm" + vmId;
    }

    private static NetworkOperatingSystem getNosForVm(Vm vm) {
        if (vm == null || vm.getHost() == null) {
            return null;
        }
        SDNDatacenter dc = (SDNDatacenter) vm.getHost().getDatacenter();
        return dc == null ? null : dc.getNOS();
    }

    /**
     * Phản ứng lại khi XGBoost đã phát hiện OVERLOAD cho một VM.
     * Chỉ giữ lại cơ chế tăng số lượng VNF: scale out (nhân bản ServiceFunction).
     * Chỉ gọi các hàm actions.* - không sửa đổi gì trong cơ chế phản ứng.
     *
     * @param vmId    id của VM bị nghi ngờ quá tải
     * @param prob    xác suất overload do XGBoost trả về (0..1)
     * @param cpuUtil utilization CPU gần nhất (tỉ lệ 0-1, dùng để ghi log)
     * @param bwUtil  utilization BW gần nhất (tỉ lệ 0-1, dùng để ghi log)
     */
    public static synchronized void reactToPrediction(int vmId, float prob,
                                                      double cpuUtil, double bwUtil) {
        double now = CloudSim.clock();
        String vmName = findVmName(vmId);

        if (Float.isNaN(prob) || prob <= OVERLOAD_PROBABILITY_THRESHOLD) {
            System.err.println("[DBG react] return: prob<=thr");
            return; // chưa đủ tín hiệu "lỗi" - không hành động
        }

        // Cooldown: tránh phản ứng dồn dập cho cùng một VM
        double last = lastReactionTime.getOrDefault(vmId, Double.NEGATIVE_INFINITY);
        if (now - last < REACTION_COOLDOWN) {
            System.err.println("[DBG react] return: cooldown");
            return;
        }

        Vm vm = NetworkOperatingSystem.findVmGlobal(vmId);
        if (vm == null) {
            System.err.println("[DBG react] return: vm null");
            return;
        }

		// Bỏ qua bản sao (duplicate) - chỉ quản lý phản ứng qua bản gốc
		NetworkOperatingSystem nos = getNosForVm(vm);
		if (nos != null) {
			ServiceFunctionForwarder forwarder = actions.getSfcForwarder(nos);

			if (forwarder != null) {
				SDNVm org = forwarder.getOriginalSF(vmId);
				
				if (org != null && org.getId() != vmId) {
					return; // đây là bản sao, không phản ứng trực tiếp
				}
			}
			ServiceFunction sf = (vm instanceof ServiceFunction) ? (ServiceFunction) vm : null;
			if (sf != null && sf.getName() != null && !sf.getName().isEmpty()) {
				vmName = sf.getName();
			} else {
				SDNVm sdnVm = (SDNVm) vm;
				if (sdnVm.getName() != null && !sdnVm.getName().isEmpty()) {
					vmName = sdnVm.getName();
				}
			}
		}

        boolean ok = actions.scaleOutVm(vm.getId(), cpuUtil, bwUtil, SCALE_OUT_BATCH);
		countReaction("SCALE_OUT");
        logReaction(vmName, vmId, now, prob, "SCALE_OUT", ok, "horizontal scale out x" + SCALE_OUT_BATCH);
        if(ok) {
            lastReactionTime.put(vmId, now);
            observationEndTime.put(vmId, now + OBSERVATION_WINDOW);
            System.err.println(now + ": VM " + vmName + " scaled out, observation until t=" + (now + OBSERVATION_WINDOW));
        }
  
     


        
	}

    /**
     * Predict XGBoost trên cửa sổ thực tế của một VM, xuất CSV rồi PHẢN ỨNG
     * ngay nếu phát hiện overload. Đây là API runtime dùng cho LSTMInference.
     *
     * @param vmName tên VM (khớp key trong NetworkOperatingSystem.getVmNameToIdMap())
     * @param window cửa sổ utilization thực tế (0-100, khớp scale lúc train)
     * @return mảng xác suất overload do XGBoost trả về
     */
    public static float[] predictXGBoostFromWindowAndReact(String vmName, float[] window) {
         float[] result = predictXGBoostFromWindow(window);
        getInstance().exportToCSV(result, "xgboost_prs.csv", vmName, CloudSim.clock());

        Integer vmId = NetworkOperatingSystem.getVmNameToIdMap().get(vmName);
         if (vmId == null) {
            System.err.println("Không tìm thấy vmId của " + vmName + " - bỏ qua phản ứng");
            return result;
        }

        double now = CloudSim.clock();
        double cpuUtil = 0.0;
        if (window != null && window.length > 0) {
            double lastVal = window[window.length - 1];
            cpuUtil = Math.max(0.0, Math.min(1.0, lastVal));
        }
        
        synchronized (XGBoostOverloadClassifier.class) {
            PendingScaleOut pending = pendingScaleOuts.get(vmId);
            if (pending != null && now >= pending.readyTime) {
                pendingScaleOuts.remove(vmId);
                if (result[0] > OVERLOAD_PROBABILITY_THRESHOLD) {
                    System.err.println(now + ": VM " + vmName + " pending scale-out executed (prob=" + String.format("%.4f", result[0]) + ")");
                    reactToPrediction(vmId, result[0], cpuUtil, 0.0);
                    return result;
                }
            }
            
            Double obsEnd = observationEndTime.get(vmId);
            if (obsEnd != null && now < obsEnd) {
                return result;
            }
            observationEndTime.remove(vmId);

            double last = lastReactionTime.getOrDefault(vmId, Double.NEGATIVE_INFINITY);
            if (now - last < REACTION_COOLDOWN) {
                return result;
            }

            if (result[0] > OVERLOAD_PROBABILITY_THRESHOLD) { 
                pendingScaleOuts.put(vmId, new PendingScaleOut(vmId, now + PENDING_SCALE_DELAY, result[0], cpuUtil, 0.0));
                System.err.println(now + ": VM " + vmName + " overload detected (prob=" + String.format("%.4f", result[0]) + "), pending scale-out at t=" + (now + PENDING_SCALE_DELAY));
            }
        }
        
        if (ConfigurationFaultScenario.isIsolated(vmId)) {
            return result;
        }

        double faultSeverity = ConfigurationFaultScenario.getFaultSeverity(vmId);
        if (faultSeverity > 0) {
            reactToConfigurationFault(vmId, faultSeverity);
        }
        
        return result;
    }

    public static synchronized void reactToHostFault(int hostId, double degradationFactor) {
        // Callback phản ứng với lỗi suy giảm host (đã tinh giản)
    }

    public static synchronized void reactToConfigurationFault(int vmId, double faultSeverity) {
        // Callback phản ứng với lỗi cấu hình VM (đã tinh giản)
    }
}
