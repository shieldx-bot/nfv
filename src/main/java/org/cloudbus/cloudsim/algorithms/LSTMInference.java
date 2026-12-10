package org.cloudbus.cloudsim.algorithms;

import com.fasterxml.jackson.annotation.JsonAlias;
import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;
import com.fasterxml.jackson.databind.ObjectMapper;

import org.cloudbus.cloudsim.core.CloudSim;
import org.tensorflow.RawTensor;
import org.tensorflow.Result;
import org.tensorflow.SavedModelBundle;
import org.tensorflow.Session;
import org.tensorflow.Tensor;
import org.tensorflow.proto.framework.MetaGraphDef;
import org.tensorflow.proto.framework.SignatureDef;
import org.tensorflow.proto.framework.TensorInfo;
import org.tensorflow.ndarray.Shape;
import org.tensorflow.ndarray.NdArrays;
import org.tensorflow.ndarray.FloatNdArray;
import org.tensorflow.ndarray.buffer.ByteDataBuffer;
import org.tensorflow.ndarray.buffer.FloatDataBuffer;
import org.tensorflow.types.TFloat32;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

public class LSTMInference {

    // ================== Inner class cho tham số scaler ==================
    @JsonIgnoreProperties(ignoreUnknown = true)
    public static class ScalerParams {
        @JsonProperty("feature_range_min")
        @JsonAlias("feature_range_min")
        public float feature_range_min;

        @JsonProperty("feature_range_max")
        @JsonAlias("feature_range_max")
        public float feature_range_max;

        @JsonProperty("data_min_")
        @JsonAlias({"data_min_", "data_min"})
        public float[] data_min_;

        @JsonProperty("data_max_")
        @JsonAlias({"data_max_", "data_max"})
        public float[] data_max_;

        @JsonProperty("data_range_")
        @JsonAlias({"data_range_", "data_range"})
        public float[] data_range_;

        @JsonProperty("scale_")
        @JsonAlias({"scale_", "scale"})
        public float[] scale_;

        @JsonProperty("min_")
        @JsonAlias({"min_"})
        public float[] min_;

        @JsonProperty("input_length")
        @JsonAlias("input_length")
        public int input_length;

        @JsonProperty("output_length")
        @JsonAlias("output_length")
        public int output_length;
    }

    // ================== Inner class cho model config ==================
    @JsonIgnoreProperties(ignoreUnknown = true)
    public static class ModelConfig {
        @JsonProperty("signature_key")
        public String signature_key;

        @JsonProperty("input_key")
        public String input_key;

        @JsonProperty("output_key")
        public String output_key;

        @JsonProperty("input_tensor_name")
        public String input_tensor_name;

        @JsonProperty("output_tensor_name")
        public String output_tensor_name;

        @JsonProperty("look_back")
        public int look_back;

        @JsonProperty("ahead")
        public int ahead;
    }

    // Cache model và scaler để tránh load lại nhiều lần
    private static SavedModelBundle cachedModel = null;
    private static ScalerParams cachedScaler = null;
    private static ModelConfig cachedConfig = null;
    private static String cachedModelDir = null;
    private static String inputTensorName = null;
    private static String outputTensorName = null;
 
    public static void loaddata() throws IOException {
        String baseDir = System.getProperty("user.dir") + File.separator + "server" + File.separator + "export_for_java" + File.separator;        
        if (!Files.exists(Paths.get(baseDir))) {
            System.err.println("Thư mục model không tồn tại: " + baseDir);
            return;
        }
        Map<String, List<Double>> list_mips_vm = input_metrix_prediction_vm.list_mips_vm;
        Map<String, List<Double>> list_bw_vm = input_metrix_prediction_vm.list_bw_vm;
        initializeModel(baseDir);

        for (Map.Entry<String, List<Double>> entry : list_mips_vm.entrySet()) {
            String key = entry.getKey();
            try {
                List<Double> fullList = entry.getValue();
                int size = fullList.size();

                int lookBack = cachedConfig != null ? cachedConfig.look_back : 30;
                int take = Math.min(lookBack, size);
                if (take < lookBack) {
                    continue; 
                }
                List<Double> lastRecords = fullList.subList(size - take, size);
                float[] inputArray = new float[lastRecords.size()];
                for (int i = 0; i < lastRecords.size(); i++) {
                    inputArray[i] = lastRecords.get(i).floatValue();
                } 
                float[] predictions = predictLSTM(inputArray); 
                float[] resultClassification;
                resultClassification = XGBoostOverloadClassifier.predictXGBoostFromWindowAndReact(key, predictions);
                XGBoostOverloadClassifier.getInstance().exportToCSV(
                resultClassification, "xgboost_prs.csv", key, CloudSim.clock()); 
            } catch (Exception e) { 
            }
        } 
        
        for (Map.Entry<String, List<Double>> entry : list_bw_vm.entrySet()) {
            String key = entry.getKey();
            try {
                List<Double> fullList = entry.getValue();
                int size = fullList.size();
                int lookBack = cachedConfig != null ? cachedConfig.look_back : 30;
                int take = Math.min(lookBack, size);
                if (take < lookBack) {
                    continue;
                }
                List<Double> lastRecords = fullList.subList(size - take, size);
                float[] inputArray = new float[lastRecords.size()];
                for (int i = 0; i < lastRecords.size(); i++) {
                    inputArray[i] = lastRecords.get(i).floatValue();
                } 
                float[] predictions = predictLSTM(inputArray); 
                float[] resultClassification;
                resultClassification = XGBoostOverloadClassifier.predictXGBoostFromWindowAndReact(key, predictions);
                XGBoostOverloadClassifier.getInstance().exportToCSV(
                resultClassification, "xgboost_prs.csv", key, CloudSim.clock()); 
            } catch (Exception e) {
             }
        }

    }

    /**
     * Khởi tạo model và scaler (chỉ load một lần)
     */
    private static void initializeModel(String modelDir) throws IOException {
        if (cachedModel != null && modelDir.equals(cachedModelDir)) {
            return; // Model đã được load
        }

        ObjectMapper mapper = new ObjectMapper();

        // Đọc scaler params
        String scalerPath = modelDir + "scaler_params.json";
        if (!Files.exists(Paths.get(scalerPath))) {
            throw new IOException("Không tìm thấy scaler_params.json tại: " + scalerPath);
        }
        cachedScaler = mapper.readValue(new File(scalerPath), ScalerParams.class);

        // Đọc model config (nếu có)
        String configPath = modelDir + "model_config.json";
        if (Files.exists(Paths.get(configPath))) {
            cachedConfig = mapper.readValue(new File(configPath), ModelConfig.class);
            inputTensorName = normalizeTensorName(cachedConfig.input_tensor_name,
                    cachedConfig.signature_key, cachedConfig.input_key);
            outputTensorName = normalizeTensorName(cachedConfig.output_tensor_name,
                    cachedConfig.signature_key, cachedConfig.output_key);
        } else {
            // Fallback: sử dụng tên tensor mặc định
            inputTensorName = "serving_default_input:0";
            outputTensorName = "StatefulPartitionedCall_1:0";
            // System.out.println("Không tìm thấy model_config.json, sử dụng tên tensor mặc định");
        }

        // Load SavedModel
        String savedModelPath = modelDir + "lstm_multistep_saved_model";
        if (!Files.exists(Paths.get(savedModelPath))) {
            // Thử tìm trực tiếp trong modelDir
            savedModelPath = modelDir;
        } 
         
        cachedModel = SavedModelBundle.load(savedModelPath, "serve");
        cachedModelDir = modelDir;

        // Ưu tiên lấy tên tensor thật từ signature của SavedModel
        // (tên Keras trong model_config.json như "keras_tensor_10" thường không tồn tại trong graph
        // sau khi export, ví dụ output thật là "StatefulPartitionedCall_1:0")
        String[] realNames = readTensorNamesFromSignature(cachedModel);
        if (realNames != null) {
            inputTensorName = realNames[0];
            outputTensorName = realNames[1];
            // System.out.println("LSTMInference tensor names from signature: input="
            //         + inputTensorName + " output=" + outputTensorName);
        }
        
        // System.out.println("Model loaded successfully!");
    }

    /**
     * Đóng model
     */
    private static void closeModel() {
        if (cachedModel != null) {
            cachedModel.close();
            cachedModel = null;
            cachedModelDir = null;
        }
    }

    /**
     * Đọc tên tensor đầu vào/đầu ra thật từ SignatureDef của SavedModel.
     * Ưu tiên signature "serving_default", fallback "serve".
     * Trả về null nếu không đọc được.
     */
    private static String[] readTensorNamesFromSignature(SavedModelBundle bundle) {
        try {
            MetaGraphDef mgd = (MetaGraphDef) bundle.metaGraphDef();
            Map<String, SignatureDef> sigs = mgd.getSignatureDefMap();
            for (String preferred : new String[]{"serving_default", "serve"}) {
                SignatureDef sd = sigs.get(preferred);
                if (sd == null || sd.getInputsMap().isEmpty() || sd.getOutputsMap().isEmpty()) {
                    continue;
                }
                String input = sd.getInputsMap().values().iterator().next().getName();
                TensorInfo outInfo = sd.getOutputsMap().get("output_0");
                if (outInfo == null) {
                    outInfo = sd.getOutputsMap().values().iterator().next();
                }
                if (input != null && outInfo != null) {
                    return new String[]{input, outInfo.getName()};
                }
            }
        } catch (Exception e) {
            System.err.println("LSTMInference: không đọc được signature: " + e.getMessage());
        }
        return null;
    }

    /**
     * Chuẩn hóa tên tensor: đảm bảo có prefix signature (serving_default_) và suffix :0.
     */
    private static String normalizeTensorName(String tensorName, String signatureKey, String key) {
        if (tensorName == null || tensorName.trim().isEmpty()) {
            tensorName = key;
        }
        String name = tensorName.trim();
        // Nếu chưa có suffix output index, thêm :0
        if (!name.matches(".*:\\d+$")) {
            name = name + ":0";
        }
        // Nếu là tên Keras nội bộ (chưa có prefix signature), bổ sung prefix
        String prefix = signatureKey + "_";
        String opPart = name.contains(":") ? name.substring(0, name.lastIndexOf(':')) : name;
        if (!opPart.startsWith(prefix) && !opPart.startsWith("StatefulPartitionedCall")) {
            name = prefix + name;
        }
        return name;
    }

    /**
     * Dự đoán LSTM cho một chuỗi dữ liệu đầu vào
     */
    public static float[] predictLSTM(float[] inputData) throws IOException {
        if (cachedModel == null || cachedScaler == null) {
            throw new IllegalStateException("Model chưa được khởi tạo. Gọi initializeModel() trước.");
        }

        // Xác định kích thước
        int inputLength = cachedScaler.input_length > 0 ? cachedScaler.input_length : 30;

        // Lấy scale và min
        float minVal, scaleVal;
        if (cachedScaler.min_ != null && cachedScaler.min_.length > 0
                && cachedScaler.scale_ != null && cachedScaler.scale_.length > 0) {
            minVal = cachedScaler.min_[0];
            scaleVal = cachedScaler.scale_[0];
        } else {
            // Fallback: derive from data
            float dataMin = cachedScaler.data_min_ != null && cachedScaler.data_min_.length > 0 
                ? cachedScaler.data_min_[0] : 0.0f;
            float dataMax = cachedScaler.data_max_ != null && cachedScaler.data_max_.length > 0 
                ? cachedScaler.data_max_[0] : 1.0f;
            float featMin = cachedScaler.feature_range_min;
            float featMax = cachedScaler.feature_range_max;
            
            float denom = dataMax - dataMin;
            scaleVal = (Math.abs(denom) > 1e-9f) ? ((featMax - featMin) / denom) : 1.0f;
            minVal = featMin - dataMin * scaleVal;
        }

        // Kiểm tra đầu vào
        if (inputData == null || inputData.length != inputLength) {
            throw new IllegalArgumentException(
                    "Expected input length " + inputLength + ", got "
                            + (inputData == null ? "null" : inputData.length));
        }

        // Scale dữ liệu
        float[] scaledInput = new float[inputData.length];
        for (int i = 0; i < inputData.length; i++) {
            scaledInput[i] = (inputData[i] - minVal) * scaleVal;
        }

        // Tạo tensor đầu vào shape (1, inputLength, 1)
        FloatNdArray inputNdArray = NdArrays.ofFloats(Shape.of(1, inputLength, 1));
        for (int i = 0; i < inputLength; i++) {
            inputNdArray.setFloat(scaledInput[i], 0, i, 0);
        }
        Tensor inputTensor = TFloat32.tensorOf(inputNdArray);

        // Chạy inference
        Session.Runner runner = cachedModel.session().runner();
        runner.feed(inputTensorName, inputTensor);
        runner.fetch(outputTensorName);
        Result result = runner.run();

        try {
            // Lấy tensor output và đọc dữ liệu float
            Tensor outputTensor = result.get(0);
            RawTensor rawOutput = outputTensor.asRawTensor();
            ByteDataBuffer byteBuffer = rawOutput.data();
            FloatDataBuffer floatBuffer = byteBuffer.asFloats();
            long numElements = outputTensor.shape().size();

            float[] scaledPredictions = new float[(int) numElements];
            for (int i = 0; i < scaledPredictions.length; i++) {
                scaledPredictions[i] = floatBuffer.getFloat(i);
            }

            // Inverse scale
            float[] finalPredictions = new float[scaledPredictions.length];
            for (int i = 0; i < scaledPredictions.length; i++) {
                finalPredictions[i] = scaledPredictions[i] / scaleVal + minVal;
            }

            return finalPredictions;
        } finally {
            result.close();
            inputTensor.close();
        }
    }

  
    public static void main(String[] args) {
        try {
            loaddata();
        } catch (IOException e) {
            e.printStackTrace();
        }
    }
}