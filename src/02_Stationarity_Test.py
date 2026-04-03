# ============================================================
# BLOCK 2: KIỂM ĐỊNH TÍNH DỪNG (STATIONARITY)
# ============================================================
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from statsmodels.tsa.stattools import adfuller

# Lấy đường dẫn của folder project
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
processed_dir = os.path.join(PROJECT_DIR, 'data', 'processed')
figures_dir = os.path.join(PROJECT_DIR, 'reports', 'figures')

# ── Load dữ liệu sạch từ Block 1 ────────────────────────────
input_csv = os.path.join(processed_dir, 'df_daily_clean.csv')
if not os.path.exists(input_csv):
    print(f"[LỖI] Không tìm thấy file {input_csv}. Vui lòng chạy 01_EDA_and_Preprocessing.py trước!")
    exit()

df_daily = pd.read_csv(input_csv,
                       index_col='datetime',
                       parse_dates=True)

FEATURES = ['PM2.5', 'TEMP', 'DEWP', 'WSPM']
print(f"Loaded: {df_daily.shape} | {df_daily.index[0].date()} → {df_daily.index[-1].date()}")

# ── 2.1 Hàm ADF Test tái sử dụng ────────────────────────────
def run_adf_test(series: pd.Series, series_name: str, significance: float = 0.05) -> dict:
    """
    Chạy Augmented Dickey-Fuller test cho một chuỗi thời gian.
    """
    result = adfuller(series.dropna(), autolag='AIC', regression='c')

    adf_stat   = result[0]
    p_value    = result[1]
    n_lags     = result[2]
    n_obs      = result[3]
    crit_vals  = result[4]   
    is_stationary = p_value < significance

    status = "✅ DỪNG" if is_stationary else "❌ KHÔNG DỪNG"
    print(f"\n{'─'*52}")
    print(f"  ADF Test — [{series_name}]  {status}")
    print(f"{'─'*52}")
    print(f"  ADF Statistic : {adf_stat:.4f}")
    print(f"  p-value       : {p_value:.6f}  (ngưỡng = {significance})")
    print(f"  Lags used     : {n_lags}  |  N observations : {n_obs}")
    print(f"  Critical values:")
    for level, val in crit_vals.items():
        marker = " ◄" if adf_stat < val else ""
        print(f"    {level:>4} : {val:.4f}{marker}")
    print(f"  Kết luận: p={'<' if is_stationary else '≥'}{significance} "
          f"→ {'Reject' if is_stationary else 'Fail to reject'} H₀")

    return {
        'name'          : series_name,
        'adf_stat'      : adf_stat,
        'p_value'       : p_value,
        'n_lags'        : n_lags,
        'is_stationary' : is_stationary,
        'd'             : 0 if is_stationary else 1
    }

# ── 2.2 ADF Test trên chuỗi GỐC (level) ────────────────────
print("\n" + "="*52)
print("  PHASE A — ADF TEST TRÊN CHUỖI GỐC")
print("="*52)

results_level = {}
for col in FEATURES:
    res = run_adf_test(df_daily[col], series_name=col)
    results_level[col] = res

# ── 2.3 Tạo chuỗi sai phân bậc 1 & ADF Test lại ────────────
# Sai phân bậc 1: Δy_t = y_t - y_{t-1}
df_diff = df_daily[FEATURES].diff().dropna()

print("\n" + "="*52)
print("  PHASE B — ADF TEST TRÊN CHUỖI SAI PHÂN BẬC 1 (d=1)")
print("="*52)

results_diff = {}
for col in FEATURES:
    res = run_adf_test(df_diff[col], series_name=f"Δ{col}")
    results_diff[col] = res

# ── 2.4 Bảng tổng hợp kết quả ───────────────────────────────
print("\n" + "="*65)
print("  TỔNG HỢP KẾT QUẢ ADF TEST")
print("="*65)
print(f"{'Biến':<10} {'p (level)':>12} {'Dừng?':>8} {'p (diff1)':>12} {'Dừng?':>8} {'d':>4}")
print("-"*65)

d_values = {}  # lưu bậc sai phân cần dùng cho ARIMA
for col in FEATURES:
    p_lv  = results_level[col]['p_value']
    st_lv = "✅" if results_level[col]['is_stationary'] else "❌"
    p_d1  = results_diff[col]['p_value']
    st_d1 = "✅" if results_diff[col]['is_stationary'] else "❌"

    d = 0 if results_level[col]['is_stationary'] else 1
    d_values[col] = d

    print(f"{col:<10} {p_lv:>12.6f} {st_lv:>8} {p_d1:>12.6f} {st_d1:>8} {d:>4}")

print("="*65)
print(f"\n📌 Kết luận bậc sai phân (d) cho từng biến:")
for col, d in d_values.items():
    print(f"   {col:8s} → d = {d}")
print(f"\n📌 Tham số d cho ARIMA(p,d,q) của PM2.5: d = {d_values['PM2.5']}")

# ── 2.5 Visualization: Chuỗi gốc vs Chuỗi sai phân ─────────
fig, axes = plt.subplots(4, 2, figsize=(16, 14))
colors_orig = ['#E24B4A', '#378ADD', '#1D9E75', '#BA7517']
colors_diff = ['#F09595', '#85B7EB', '#5DCAA5', '#EF9F27']

for i, col in enumerate(FEATURES):
    # Cột trái: chuỗi gốc
    ax_l = axes[i, 0]
    ax_l.plot(df_daily.index, df_daily[col],
              color=colors_orig[i], linewidth=0.8, alpha=0.9)

    p_orig = results_level[col]['p_value']
    status_orig = "DỪNG ✅" if results_level[col]['is_stationary'] else "KHÔNG DỪNG ❌"
    ax_l.set_title(f'{col} — Chuỗi gốc\np-value={p_orig:.4f} → {status_orig}',
                   fontsize=9, fontweight='bold')
    ax_l.set_ylabel(col)

    # Cột phải: chuỗi sai phân bậc 1
    ax_r = axes[i, 1]
    ax_r.plot(df_diff.index, df_diff[col],
              color=colors_diff[i], linewidth=0.8, alpha=0.9)
    ax_r.axhline(0, color='gray', linewidth=0.8, linestyle='--')

    p_diff = results_diff[col]['p_value']
    status_diff = "DỪNG ✅" if results_diff[col]['is_stationary'] else "KHÔNG DỪNG ❌"
    ax_r.set_title(f'Δ{col} — Sai phân bậc 1\np-value={p_diff:.6f} → {status_diff}',
                   fontsize=9, fontweight='bold')
    ax_r.set_ylabel(f'Δ{col}')

    # Format trục x
    for ax in [ax_l, ax_r]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.tick_params(axis='x', rotation=0)
        ax.grid(True, alpha=0.3)

axes[0, 0].set_title(
    f'PM2.5 — Chuỗi gốc\n'
    f'p-value={results_level["PM2.5"]["p_value"]:.4f} → '
    + ("DỪNG ✅" if results_level["PM2.5"]["is_stationary"] else "KHÔNG DỪNG ❌"),
    fontsize=9, fontweight='bold'
)

fig.suptitle('Stationarity Check — Chuỗi gốc vs Sai phân bậc 1',
             fontsize=13, fontweight='bold', y=1.01)

# Chú thích cột
axes[0, 0].annotate('Chuỗi GỐC (level)', xy=(0.5, 1.12),
                    xycoords='axes fraction', ha='center', fontsize=11,
                    fontweight='bold', color='#3d3d3a')
axes[0, 1].annotate('Sai phân bậc 1 (d=1)', xy=(0.5, 1.12),
                    xycoords='axes fraction', ha='center', fontsize=11,
                    fontweight='bold', color='#3d3d3a')
plt.tight_layout()

output_png = os.path.join(figures_dir, '05_stationarity_check.png')
plt.savefig(output_png, dpi=150, bbox_inches='tight')
plt.close() # Đóng plt để Terminal chạy nối tiếp

# ── 2.6 Lưu kết quả & DataFrame sai phân ───────────────────
output_diff_csv = os.path.join(processed_dir, 'df_daily_diff.csv')
output_d_csv = os.path.join(processed_dir, 'adf_d_values.csv')

df_diff.to_csv(output_diff_csv)
d_df = pd.DataFrame.from_dict(d_values, orient='index', columns=['d'])
d_df.to_csv(output_d_csv)

print("\n✅ Block 2 hoàn tất!")
print(f"   Chuỗi sai phân      → {output_diff_csv}")
print(f"   Bảng tham số d      → {output_d_csv}") 
print(f"   Ảnh Plot Stationarity → {output_png}")
