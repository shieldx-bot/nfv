# Bộ sinh workload Fourier series cho CloudSimSDN (-NFV)

Bộ công cụ Python sinh **file workload CSV tương thích CloudSimSDN** với cường độ
tải MIPS (CPU) và băng thông (BW) là **chuỗi Fourier series**, nhằm tạo ra các
kịch bản khiến VM "khóa tải" (saturation 100%) ở cả CPU lẫn mạng — phục vụ thử
nghiệm các thuật toán phát hiện/quản lý overload (xem `input_metrix_prediction_vm.java`,
`XGBoostOverloadClassifier.java`, cơ chế autoscaling SFC trong dự án).

```
workload_fourier/
├── fourier_workload.py  # TOÀN BỘ logic: topology + Fourier + parser/generator
│                        #   + analyzer + plotting + CLI (một file duy nhất)
├── run_simulation.sh    # chạy trình mô phỏng CloudSimSDN với workload đã sinh
├── requirements.txt
└── README.md
```

Toàn bộ logic sinh dữ liệu nằm trong **một file duy nhất** `fourier_workload.py`:
hằng số topology & năng lực VM/link, profile Fourier series (căn đỉnh tại `t_peak`),
đọc/ghi CSV đúng định dạng `WorkloadParser.java`, bộ sinh kịch bản (Poisson arrival),
phân tích cường độ tải MIPS/BW + phát hiện overload, và vẽ biểu đồ.

## 1. Định dạng workload CloudSimSDN (đã đối chiếu `WorkloadParser.java`)

Mỗi dòng CSV mô tả **một request đi qua chuỗi SFC**:

```
atime, submit_vm, submit_pkt,
cloudlet_0, link_0, dst_vm_1, pkt_0,   # xử lý CPU tại submit_vm rồi truyền tới dst_vm_1
cloudlet_1, link_1, dst_vm_2, pkt_1,   # xử lý CPU tại dst_vm_1 ...
...
cloudlet_final                          # xử lý CPU cuối cùng (không truyền nữa)
```

Workload tham chiếu `sdn-example-workload-normal-user.csv` dùng chuỗi:

```
vm01 -> vm02 -> vm03 -> vm02 -> vm01     (link "default")
```

| Trường | Đơn vị | Ý nghĩa |
|---|---|---|
| `atime` | giây | thời điểm gửi request |
| `cloudlet_len` | MI (x `CPU_SIZE_MULTIPLY`) | khối lượng xử lý CPU tại VM |
| `pkt_size` | bytes (x `NETWORK_PACKET_SIZE_MULTIPLY`) | dữ liệu truyền qua link |

**Đơn vị năng lực** (xác nhận từ mã nguồn):
`NetworkOperatingSystem.bandwidthWithinSameHost = 1500000000` được chú thích
"12Gbps = 1.5GBytes/sec" → **băng thông là bytes/giây**, VM MIPS là MI/giây.
Với `sdn-example-virtual.json`: VM mips = 30.000.000; link `default` ≈ 660.000 bytes/s.

## 2. Mô hình Fourier series

Cường độ tải mục tiêu là tổng của offset + trend + các điều hòa:

```
f(t) = a0 + trend·t + Σ_k A_k · sin(2π·f_k·t + φ_k)
```

- **CPU (MIPS):** `cpu_demand[vm](t)` = MI/giây phải gửi tới `vm`.
  Overload khi `cpu_demand[vm](t) > mips_vm` → hàng đợi CPU tăng → VM 100% ("khóa tải MIPS").
- **BW:** `bw_demand[link](t)` = bytes/giây đưa vào link.
  Overload khi `bw_demand[link](t) > bw_link` → nghẽn link ("khóa tải BW").
- **Arrivals:** quá trình Poisson biến thiên theo thời gian với tốc độ `arrival_rate(t)`
  (phương pháp *thinning*), tái hiện inter-arrival bất đều như workload thực.

Với mỗi request đến tại `t`:
- cloudlet ở vị trí i = `cpu_demand[proc_vm](t) · w / arrival_rate(t)`
- pkt ở link j = `bw_demand[link_j](t) / arrival_rate(t)`

Các điều hòa được **căn đỉnh** (phase-aligned) tại `t_peak` — chọn
`φ_k = π/2 − 2π·f_k·t_peak` để mọi `sin` cùng đạt cực đại tại `t_peak`, khuếch đại
tải đúng lúc muốn "khóa tải" VM.

## 3. Các kịch bản có sẵn

| Kịch bản | Mô tả | Đỉnh tải |
|---|---|---|
| `fourier_normal` | dao động như tải chuẩn (24–65%) | CPU & BW < 70% |
| `fourier_mips_overload` | VM bão hòa MIPS | CPU ≈ 135%, BW < 70% |
| `fourier_bw_overload` | link nghẽn băng thông | BW ≈ 135%, CPU < 70% |
| `fourier_dual_overload` | cả MIPS lẫn BW vượt 100% cùng lúc | CPU & BW ≈ 135% |
| `fourier_ramp` | tăng tuyến tính 30% → 140% | bão hòa duy trì ở nửa sau |
| `fourier_burst` | xung tải hẹp (5 điều hòa) đạt 160% | CPU & BW ≈ 160% |
| `fourier_timeout` | quá tải VNF kéo dài 300-400%, arrival bursty 60-140 req/s, tích lũy hàng đợi >60s | VNF CPU 300-400%, nhiều workload timeout (`Configuration.TIME_OUT=60s`) |

## 4. Sử dụng

```bash
cd /path/to/CloudSimSDN
source .venv/bin/activate          # có sẵn numpy 2.5.2, matplotlib 3.11.1
PY=python3; FW=workload_fourier/fourier_workload.py

# Liệt kê kịch bản
$PY $FW list

# Sinh một kịch bản (kèm kiểm chứng cường độ đạt được)
$PY $FW generate --scenario fourier_dual_overload --horizon 30 \
    --out data/fourier_dual_overload.csv

# Sinh toàn bộ kịch bản + biểu đồ
$PY $FW all --outdir data/generated --horizon 30 --plot

# Phân tích workload (tham chiếu và workload tự sinh)
$PY $FW analyze sdn-example-workload-normal-user.csv --window 1.0
$PY $FW analyze data/generated/fourier_dual_overload.csv \
    --window 0.5 --threshold 1.0 --plot --json-out report/dual.json

# Vẽ biểu đồ riêng
$PY $FW plot data/generated/fourier_dual_overload.csv --outdir report
```

Sau đó chạy mô phỏng CloudSimSDN với file workload mới
(không cần sửa bất kỳ file Java nào - script chỉ xây classpath từ `~/.m2`):

```bash
bash workload_fourier/run_simulation.sh MFF 1 \
    sdn-example-physical.json sdn-example-virtual.json ./ \
    data/generated/fourier_dual_overload.csv
```

> Kết quả mô phỏng với `fourier_dual_overload` (đã kiểm chứng bằng trình mô phỏng thật):
> `vm_utilization.csv` cho thấy vm01 đạt 98.8% tại 5s và 100% tại 10s — đúng cửa sổ
> đỉnh Fourier (t_peak) đã thiết kế. Lỗi `NullPointerException` ở cuối
> (`WorkloadResultWriter.printStatistics`, `LogWriter.out = null`) là vấn đề có sẵn
> của fork này — files `result_*.csv` của chính workload tham chiếu cũng 0 bytes.

## 5. Đọc kết quả phân tích

Lệnh `analyze` trong `fourier_workload.py` tính **cường độ tải (traffic intensity)** theo cửa sổ trượt W:

```
intensity[vm](t)  = Σ cloudlet_len gửi tới vm trong [t, t+W) / (mips_vm · W)
intensity[link](t)= Σ pkt_size vào link trong [t, t+W) / (bw_link · W)
```

- `intensity < 1.0`: tải dưới năng lực, VM hoạt động bình thường.
- `intensity ≥ 1.0`: tải vượt năng lực → hàng đợi tăng không giới hạn,
  VM/link "khóa tải" ở 100% (overload episode). Bảng kết quả liệt kê
  `mean`, `max`, tỉ lệ thời gian overload và từng đợt overload (bắt đầu – kết thúc – đỉnh).

## 6. Phụ thuộc

- Bắt buộc: Python 3.9+ (chỉ dùng thư viện chuẩn).
- Tùy chọn: `numpy` (tính toán nhanh, đã có trong `.venv`), `matplotlib` (vẽ biểu đồ).