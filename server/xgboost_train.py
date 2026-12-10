# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-

# """
# Huấn luyện mô hình XGBoost để phân loại trạng thái quá tải từ các đặc trưng trích xuất.
# Dữ liệu đầu vào: features_mips.csv hoặc features_bw.csv
# Đầu ra: mô hình đã lưu (file .json hoặc .pkl) và các chỉ số đánh giá.
# """

# import pandas as pd
# import numpy as np
# import xgboost as xgb
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score
# import joblib
# import os

# # ========================= CẤU HÌNH =========================
# # Chọn loại tài nguyên: 'mips' hoặc 'bw'
# RESOURCE = 'bw'  # hoặc 'bw'

# # File đặc trưng tương ứng
# FEATURE_FILE = f'features_{RESOURCE}.csv'

# # Ngưỡng để tạo nhãn quá tải
# # Dựa trên cột overload_ratio: nếu tỷ lệ thời gian vượt ngưỡng > 0.5 -> quá tải
# OVERLOAD_RATIO_THRESHOLD = 0.6

# # Tên file lưu model
# MODEL_SAVE_PATH = f'xgboost_{RESOURCE}_overload_model.json'  # dùng JSON để lưu XGBoost

# # ========================= ĐỌC DỮ LIỆU =========================
# print(f"📂 Đọc file đặc trưng: {FEATURE_FILE}")
# df = pd.read_csv(FEATURE_FILE)

# print(f"✅ Dữ liệu có {df.shape[0]} mẫu, {df.shape[1]} cột")
# print("Các cột:", list(df.columns))

# # ========================= TẠO NHÃN =========================
# # Sử dụng cột overload_ratio để tạo nhãn nhị phân
# # Nếu overload_ratio > ngưỡng => quá tải (1), ngược lại (0)
# df['label'] = (df['overload_ratio'] > OVERLOAD_RATIO_THRESHOLD).astype(int)

# # Kiểm tra phân bố nhãn
# print("\n📊 Phân bố nhãn:")
# print(df['label'].value_counts())

# # ========================= CHUẨN BỊ DỮ LIỆU =========================
# # Chọn các cột đặc trưng (loại bỏ cột thời gian và nhãn)
# feature_cols = [
#     'mean', 'std', 'min', 'max', 'median', 'skew', 'kurtosis',
#     'spectral_centroid', 'spectral_bandwidth',
#     'overload_ratio', 'overload_count'
# ]

# X = df[feature_cols].values
# y = df['label'].values

# # Chia dữ liệu train/test (80% train, 20% test)
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.1, random_state=42, stratify=y
# )

# print(f"\n🔀 Kích thước tập train: {X_train.shape[0]} mẫu")
# print(f"🔀 Kích thước tập test: {X_test.shape[0]} mẫu")

# # ========================= HUẤN LUYỆN MÔ HÌNH =========================
# # Khởi tạo mô hình XGBoost Classifier
# model = xgb.XGBClassifier(
#     n_estimators=200,          # số cây
#     max_depth=6,               # độ sâu tối đa
#     learning_rate=0.1,         # tốc độ học
#     subsample=0.8,             # tỷ lệ mẫu cho mỗi cây
#     colsample_bytree=0.8,      # tỷ lệ đặc trưng cho mỗi cây
#     objective='binary:logistic',  # bài toán phân loại nhị phân
#     random_state=42,
#     eval_metric='logloss',
#     use_label_encoder=False
# )

# print("\n🚀 Bắt đầu huấn luyện mô hình XGBoost...")
# model.fit(X_train, y_train)

# # ========================= ĐÁNH GIÁ MÔ HÌNH =========================
# # Dự đoán trên tập test
# y_pred = model.predict(X_test)
# y_pred_proba = model.predict_proba(X_test)[:, 1]  # xác suất lớp 1

# # Tính các chỉ số
# accuracy = accuracy_score(y_test, y_pred)
# auc = roc_auc_score(y_test, y_pred_proba)
# conf_matrix = confusion_matrix(y_test, y_pred)

# print("\n📈 KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP TEST")
# print(f"Accuracy: {accuracy:.4f}")
# print(f"AUC: {auc:.4f}")
# print("Confusion Matrix:")
# print(conf_matrix)
# print("\nClassification Report:")
# print(classification_report(y_test, y_pred, target_names=['Không quá tải', 'Quá tải']))

# # ========================= LƯU MÔ HÌNH =========================
# # Lưu model dưới dạng JSON (XGBoost native)
# model.save_model(MODEL_SAVE_PATH)
# print(f"\n💾 Đã lưu mô hình vào: {MODEL_SAVE_PATH}")

# # Hoặc lưu bằng joblib (toàn bộ pipeline nếu cần)
# joblib.dump(model, f'xgboost_{RESOURCE}_overload_model.pkl')
# print(f"💾 Đã lưu mô hình (joblib) vào: xgboost_{RESOURCE}_overload_model.pkl")

# # ========================= HƯỚNG DẪN SỬ DỤNG MODEL ĐỂ DỰ ĐOÁN =========================
# print("\n" + "="*60)
# print("HƯỚNG DẪN NẠP MÔ HÌNH VÀ DỰ ĐOÁN")
# print("="*60)
# print("""
# # Nạp mô hình đã lưu
# loaded_model = xgb.XGBClassifier()
# loaded_model.load_model('{}')

# # Dự đoán cho dữ liệu mới (ví dụ lấy 5 mẫu đầu của X_test)
# sample = X_test[:5]
# predictions = loaded_model.predict(sample)
# print("Dự đoán (0: không quá tải, 1: quá tải):", predictions)

# # Nếu muốn dùng joblib:
# # loaded_model = joblib.load('xgboost_{}_overload_model.pkl')
# """.format(MODEL_SAVE_PATH, RESOURCE))

# print("\n✅ HOÀN TẤT!")




#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Huấn luyện XGBoost phân loại nhị phân: 0 = bình thường, 1 = lỗi
(lỗi gộp: quá tải / suy giảm tài nguyên / gián đoạn).
Đầu vào : features_mips.csv (do script sinh + trích đặc trưng tạo ra)
Đầu ra  : mô hình (.json, .pkl), biểu đồ đánh giá, báo cáo chỉ số.
"""

import numpy as np
import pandas as pd
import xgboost as xgb
import joblib
import matplotlib
matplotlib.use('Agg')          # lưu ảnh ra file, không cần giao diện
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score,
                             roc_auc_score, roc_curve, f1_score)

# ========================= CẤU HÌNH =========================
FEATURE_FILE = '/home/shieldx/Documents/project_backup/project/CloudSimSDN/features_mips.csv'
MODEL_JSON = 'xgboost_mips_fault_model.json'
MODEL_PKL = 'xgboost_mips_fault_model.pkl'
RANDOM_SEED = 42

FEATURE_COLS = [
    'mean', 'std', 'min', 'max', 'median', 'skew', 'kurtosis',
    'spectral_centroid', 'spectral_bandwidth',
    'overload_ratio', 'zero_ratio', 'trend_slope', 'delta_half',
]

DO_CROSS_VALIDATION = True     # kiểm tra độ ổn định bằng GroupKFold
N_FOLDS = 5

# ========================= ĐỌC DỮ LIỆU =========================
print(f"📂 Đọc {FEATURE_FILE}")
df = pd.read_csv(FEATURE_FILE)
print(f"✅ {len(df)} cửa sổ, {df['scenario_id'].nunique()} kịch bản")

# Kiểm tra dữ liệu
missing = [c for c in FEATURE_COLS + ['label', 'scenario_id'] if c not in df.columns]
if missing:
    raise ValueError(f"Thiếu cột: {missing}")

n_bad = (~np.isfinite(df[FEATURE_COLS].values)).sum()
if n_bad > 0:
    print(f"⚠️ Có {n_bad} giá trị NaN/inf -> thay bằng 0")
    df[FEATURE_COLS] = df[FEATURE_COLS].replace([np.inf, -np.inf], np.nan).fillna(0)

print("\n📊 Phân bố nhãn:")
print(df['label'].value_counts().sort_index())

X = df[FEATURE_COLS].values
y = df['label'].values
groups = df['scenario_id'].values
ftype = df['fault_type'].values

# ========================= CHIA TRAIN / VAL / TEST THEO KỊCH BẢN =========================
# Chia theo scenario_id để các cửa sổ liền kề của cùng 1 kịch bản không rơi vào cả train lẫn test.
gss1 = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=RANDOM_SEED)
trainval_idx, test_idx = next(gss1.split(X, y, groups))

gss2 = GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=RANDOM_SEED)  # 0.125*0.8 = 10%
tr_rel, val_rel = next(gss2.split(X[trainval_idx], y[trainval_idx], groups[trainval_idx]))
train_idx, val_idx = trainval_idx[tr_rel], trainval_idx[val_rel]

X_train, y_train = X[train_idx], y[train_idx]
X_val, y_val = X[val_idx], y[val_idx]
X_test, y_test = X[test_idx], y[test_idx]
ftype_test = ftype[test_idx]

print(f"\n🔀 Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)} cửa sổ")
print(f"   Kịch bản: train={len(set(groups[train_idx]))}, "
      f"val={len(set(groups[val_idx]))}, test={len(set(groups[test_idx]))}")

# ========================= HUẤN LUYỆN =========================
neg, pos = (y_train == 0).sum(), (y_train == 1).sum()

params = dict(
    n_estimators=1000,          # đặt lớn, early stopping sẽ tự dừng
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    reg_lambda=1.0,
    objective='binary:logistic',
    eval_metric=['logloss', 'auc'],
    scale_pos_weight=neg / max(pos, 1),
    tree_method='hist',
    n_jobs=-1,
    random_state=RANDOM_SEED,
    early_stopping_rounds=30,
)

model = xgb.XGBClassifier(**params)

print("\n🚀 Bắt đầu huấn luyện (có early stopping trên tập validation)...")
model.fit(
    X_train, y_train,
    eval_set=[(X_train, y_train), (X_val, y_val)],
    verbose=50,
)
print(f"✅ Số cây tối ưu: {model.best_iteration + 1}")

# ========================= ĐÁNH GIÁ TRÊN TEST =========================
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)
f1 = f1_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\n" + "=" * 60)
print("📈 KẾT QUẢ TRÊN TẬP TEST")
print("=" * 60)
print(f"Accuracy: {acc:.4f}")
print(f"AUC:      {auc:.4f}")
print(f"F1 (lỗi): {f1:.4f}")
print("Confusion Matrix (hàng=thực tế, cột=dự đoán):")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Bình thường', 'Lỗi'], digits=4))

# Recall theo từng loại lỗi
print("🔍 Tỷ lệ phát hiện đúng theo từng loại (trong tập test):")
for ft in ['normal', 'overload', 'degradation', 'outage']:
    m = ftype_test == ft
    if m.sum() == 0:
        continue
    if ft == 'normal':
        rate = (y_pred[m] == 0).mean()
        print(f"  {ft:12s}: {rate:.4f} (nhận đúng là bình thường)  [{m.sum()} cửa sổ]")
    else:
        rate = (y_pred[m] == 1).mean()
        print(f"  {ft:12s}: {rate:.4f} (phát hiện là lỗi)          [{m.sum()} cửa sổ]")

# ========================= CROSS-VALIDATION =========================
if DO_CROSS_VALIDATION:
    print(f"\n🔁 Cross-validation {N_FOLDS}-fold (chia theo kịch bản)...")
    gkf = GroupKFold(n_splits=N_FOLDS)
    accs, aucs = [], []
    n_trees = model.best_iteration + 1
    cv_params = {k: v for k, v in params.items()
                 if k not in ('early_stopping_rounds', 'n_estimators', 'eval_metric')}
    for f, (tr, te) in enumerate(gkf.split(X, y, groups), 1):
        m = xgb.XGBClassifier(n_estimators=n_trees, eval_metric='logloss', **cv_params)
        m.fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        accs.append(accuracy_score(y[te], p > 0.5))
        aucs.append(roc_auc_score(y[te], p))
        print(f"  Fold {f}: acc={accs[-1]:.4f}  auc={aucs[-1]:.4f}")
    print(f"  => Accuracy: {np.mean(accs):.4f} ± {np.std(accs):.4f}")
    print(f"  => AUC:      {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")

# ========================= ĐỘ QUAN TRỌNG ĐẶC TRƯNG =========================
imp = sorted(zip(FEATURE_COLS, model.feature_importances_), key=lambda z: -z[1])
print("\n⭐ Độ quan trọng đặc trưng:")
for name, v in imp:
    print(f"  {name:20s} {v:.4f}")

# ========================= VẼ BIỂU ĐỒ =========================
fig, axes = plt.subplots(2, 2, figsize=(13, 10))

# 1) Đường cong học (logloss)
res = model.evals_result()
axes[0, 0].plot(res['validation_0']['logloss'], label='Train')
axes[0, 0].plot(res['validation_1']['logloss'], label='Validation')
axes[0, 0].axvline(model.best_iteration, color='gray', ls='--', lw=0.8, label='Dừng tối ưu')
axes[0, 0].set_title('Đường cong học (logloss)')
axes[0, 0].set_xlabel('Số cây'); axes[0, 0].set_ylabel('logloss')
axes[0, 0].legend(); axes[0, 0].grid(alpha=0.3)

# 2) ROC
fpr, tpr, _ = roc_curve(y_test, y_proba)
axes[0, 1].plot(fpr, tpr, label=f'AUC = {auc:.4f}')
axes[0, 1].plot([0, 1], [0, 1], 'k--', lw=0.8)
axes[0, 1].set_title('Đường cong ROC (test)')
axes[0, 1].set_xlabel('False Positive Rate'); axes[0, 1].set_ylabel('True Positive Rate')
axes[0, 1].legend(); axes[0, 1].grid(alpha=0.3)

# 3) Ma trận nhầm lẫn
im = axes[1, 0].imshow(cm, cmap='Blues')
axes[1, 0].set_xticks([0, 1]); axes[1, 0].set_yticks([0, 1])
axes[1, 0].set_xticklabels(['Bình thường', 'Lỗi']); axes[1, 0].set_yticklabels(['Bình thường', 'Lỗi'])
axes[1, 0].set_xlabel('Dự đoán'); axes[1, 0].set_ylabel('Thực tế')
axes[1, 0].set_title('Ma trận nhầm lẫn (test)')
for i in range(2):
    for j in range(2):
        axes[1, 0].text(j, i, f'{cm[i, j]}', ha='center', va='center',
                        color='white' if cm[i, j] > cm.max() / 2 else 'black', fontsize=14)
fig.colorbar(im, ax=axes[1, 0], fraction=0.046)

# 4) Độ quan trọng đặc trưng
names = [n for n, _ in imp][::-1]
vals = [v for _, v in imp][::-1]
axes[1, 1].barh(names, vals, color='steelblue')
axes[1, 1].set_title('Độ quan trọng đặc trưng')
axes[1, 1].grid(alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('xgboost_mips_evaluation.png', dpi=150)
print("\n🖼️ Đã lưu biểu đồ: xgboost_mips_evaluation.png")

# ========================= LƯU MÔ HÌNH =========================
model.save_model(MODEL_JSON)
joblib.dump(model, MODEL_PKL)
print(f"💾 Đã lưu mô hình: {MODEL_JSON} và {MODEL_PKL}")

# ========================= KIỂM TRA NẠP LẠI & DỰ ĐOÁN =========================
loaded = xgb.XGBClassifier()
loaded.load_model(MODEL_JSON)
sample = X_test[:5]
pred = loaded.predict(sample)
proba = loaded.predict_proba(sample)[:, 1]
print("\n🔮 Thử dự đoán 5 mẫu đầu của tập test bằng mô hình đã nạp lại:")
for i, (p, pr, t) in enumerate(zip(pred, proba, y_test[:5])):
    print(f"  Mẫu {i}: dự đoán={p} (xác suất lỗi={pr:.3f}) | thực tế={t}")

print("\n✅ HOÀN TẤT!")