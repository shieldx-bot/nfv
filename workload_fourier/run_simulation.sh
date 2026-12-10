#!/usr/bin/env bash
# Chạy mô phỏng CloudSimSDN (StartExperimentSFC) với workload Fourier tự sinh.
# Script chỉ xây classpath từ target/classes + các jar trong ~/.m2 - KHÔNG sửa file Java.
#
# Cách dùng:
#   bash workload_fourier/run_simulation.sh <policy> <sfc_on> [physical.json] [virtual.json] [working_dir] [workload.csv ...]
#
# Ví dụ:
#   bash workload_fourier/run_simulation.sh MFF 1 sdn-example-physical.json sdn-example-virtual.json ./ data/generated/fourier_dual_overload.csv
#
# Ghi chú: lỗi NullPointerException ở cuối (WorkloadResultWriter.printStatistics, LogWriter.out null)
# là vấn đề có sẵn của fork này (file result_* cũng 0 byte khi chạy workload tham chiếu),
# không liên quan đến định dạng workload sinh ra.

set -euo pipefail

M2="${HOME}/.m2/repository"
CP="target/classes"

req() { # req <group-path> <artifact-version> [alternative-glob]
  local group="$1" version="$2" artifact="${3:-}"
  local dist
  dist="$(find "${M2}/${group}" -maxdepth 2 -name "${artifact:-*.jar}" 2>/dev/null \
    | grep -vE "sources|javadoc" | sort | tail -1 || true)"
  if [ -z "${dist}" ]; then
    echo "[WARN] khong tim thay jar: ${group} ${version} (${artifact:-*.jar})" >&2
    return
  fi
  CP="${CP}:${dist}"
}

req com/google/guava/guava 17.0 "guava-17.0.jar"
req com/googlecode/json-simple/json-simple 1.1.1 "json-simple-1.1.1.jar"
req org/apache/commons/commons-math3 3.6.1 "commons-math3-3.6.1.jar"
req org/tensorflow/tensorflow-core-platform 0.5.0 "tensorflow-core-platform-0.5.0.jar"
req org/tensorflow/tensorflow-core-api 0.5.0 "tensorflow-core-api-0.5.0.jar"
req org/tensorflow/tensorflow-core-api 0.5.0 "tensorflow-core-api-0.5.0-linux-x86_64.jar"
req org/tensorflow/ndarray 0.4.0 "ndarray-0.4.0.jar"
req ml/dmlc/xgboost4j_2.12 1.6.2 "xgboost4j_2.12-1.6.2.jar"
req com/fasterxml/jackson/core/jackson-databind 2.15.2 "jackson-databind-2.15.2.jar"
req com/fasterxml/jackson/core/jackson-core 2.15.2 "jackson-core-2.15.2.jar"
req com/fasterxml/jackson/core/jackson-annotations 2.15.2 "jackson-annotations-2.15.2.jar"
req com/opencsv/opencsv 4.6 "opencsv-4.6.jar"
req org/slf4j/slf4j-simple 1.7.36 "slf4j-simple-1.7.36.jar"
req org/slf4j/slf4j-api 1.7.36 "slf4j-api-1.7.36.jar"
req commons-logging/commons-logging 1.2 "commons-logging-1.2.jar"
req com/google/protobuf/protobuf-java 3.19.4 "protobuf-java-3.19.4.jar"
req com/esotericsoftware/kryo 4.0.2 "kryo-4.0.2.jar"
req com/esotericsoftware/reflectasm 1.11.3 "reflectasm-1.11.3.jar"
req com/esotericsoftware/minlog 1.3.0 "minlog-1.3.0.jar"
req org/objenesis/objenesis 2.5.1 "objenesis-2.5.1.jar"
req org/bytedeco/javacpp 1.5.8 "javacpp-1.5.8.jar"
req org/bytedeco/javacpp 1.5.8 "javacpp-1.5.8-linux-x86_64.jar"

exec java -cp "${CP}" org.cloudbus.cloudsim.sdn.example.StartExperimentSFC "$@"