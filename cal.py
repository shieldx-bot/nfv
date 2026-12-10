
import pandas as pd

# ====== CẤU HÌNH =====
INPUT_CSV = "/home/shieldx/Documents/project_backup/project/CloudSimSDN/host_utilization.csv"
OUTPUT_CSV = "utilization_percent.csv"


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=["host", "timestamp", "util"])
    return df


def compute_metrics(df: pd.DataFrame) -> pd.DataFrame:
    n_hosts_total = df["host"].nunique()

    grouped = df.groupby("timestamp")

    # (1) Naive average: tổng util / tổng số host (kể cả host = 0)
    naive_avg_pct = grouped["util"].mean() * 100

    # (2) Active-only average: chỉ tính trên host có util > 0
    def _active_mean(s: pd.Series) -> float:
        active = s[s > 0]
        return active.mean() * 100 if len(active) > 0 else 0.0

    active_avg_pct = grouped["util"].apply(_active_mean)

    # (3) Số host active mỗi thời điểm
    n_active = grouped["util"].apply(lambda s: int((s > 0).sum()))

    # (4) Tỉ lệ host active / tổng host (%)
    active_ratio_pct = n_active / n_hosts_total * 100

    result = pd.DataFrame({
        "naive_avg_percent": naive_avg_pct,
        "active_only_avg_percent": active_avg_pct,
        "n_active_hosts": n_active,
        "n_total_hosts": n_hosts_total,
        "active_ratio_percent": active_ratio_pct,
    })
    return result


def compute_overall_metric(df: pd.DataFrame) -> dict:
    """
    Tính MỘT chỉ số % duy nhất, gộp trên TOÀN BỘ timestep của mô phỏng.
    (tổng tài nguyên tiêu thụ / tổng tài nguyên cấp phát, cộng dồn qua tất cả
    host và tất cả timestep — không phải trung bình của trung bình theo timestamp)
    """
    n_hosts = df["host"].nunique()
    n_timesteps = df["timestamp"].nunique()

    # Naive: tổng util cộng dồn / (số host x số timestep) -> đúng nghĩa
    # "tổng tài nguyên tiêu thụ / tổng tài nguyên cấp phát" trên toàn hệ thống
    total_used = df["util"].sum()
    total_capacity = n_hosts * n_timesteps  # mỗi host-timestep có capacity chuẩn hóa = 1.0
    overall_naive_pct = total_used / total_capacity * 100

    # Active-only: chỉ tính trên các cặp (host, timestep) có util > 0
    active_rows = df[df["util"] > 0]
    overall_active_pct = active_rows["util"].mean() * 100 if len(active_rows) > 0 else 0.0

    # Tỉ lệ host-timestep active trên tổng số host-timestep có thể có
    overall_active_ratio_pct = len(active_rows) / total_capacity * 100

    return {
        "n_hosts": n_hosts,
        "n_timesteps": n_timesteps,
        "total_host_timesteps": total_capacity,
        "overall_naive_percent": overall_naive_pct,
        "overall_active_only_percent": overall_active_pct,
        "overall_active_ratio_percent": overall_active_ratio_pct,
    }


def print_summary(result: pd.DataFrame, overall: dict) -> None:
    print("=" * 65)
    print("CHỈ SỐ % TỔNG HỢP TRÊN TOÀN BỘ TIMESTEP MÔ PHỎNG")
    print("=" * 65)
    print(f"Số host                                   : {overall['n_hosts']}")
    print(f"Số timestep                                : {overall['n_timesteps']}")
    print(f"Tổng số cặp (host, timestep)                : {overall['total_host_timesteps']}")
    print("-" * 65)
    print(f"Naive utilization (%)  (tổng dùng/tổng cấp) : {overall['overall_naive_percent']:.2f}%")
    print(f"Active-only utilization (%)                 : {overall['overall_active_only_percent']:.2f}%")
    print(f"Tỉ lệ (host,timestep) đang active (%)       : {overall['overall_active_ratio_percent']:.2f}%")
    print("=" * 65)
    print()
    print("Tham khảo thêm (trung bình của các giá trị theo-từng-timestamp):")
    print(f"  mean(naive_avg_percent theo t)       = {result['naive_avg_percent'].mean():.2f}%")
    print(f"  mean(active_only_avg_percent theo t) = {result['active_only_avg_percent'].mean():.2f}%")
    print(f"  mean(n_active_hosts theo t)          = {result['n_active_hosts'].mean():.2f} "
          f"/ {int(result['n_total_hosts'].iloc[0])}")


def main():
    df = load_data(INPUT_CSV)
    result = compute_metrics(df)
    overall = compute_overall_metric(df)

    result.to_csv(OUTPUT_CSV, index_label="timestamp")
    print(f"Đã ghi chi tiết theo từng timestamp vào: {OUTPUT_CSV}\n")

    print_summary(result, overall)


if __name__ == "__main__":
    main()
