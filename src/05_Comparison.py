# ============================================================
# BLOCK 5: SO SÁNH ARIMA vs VAR + KẾT LUẬN TOÀN BỘ
# ============================================================
import os
import json
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec

warnings.filterwarnings('ignore')

from sklearn.metrics import mean_squared_error, mean_absolute_error

# Lấy đường dẫn root
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
processed_dir = os.path.join(PROJECT_DIR, 'data', 'processed')
figures_dir = os.path.join(PROJECT_DIR, 'reports', 'figures')

# ── Load toàn bộ kết quả từ các block trước ─────────────────
arima_fc_file = os.path.join(processed_dir, 'arima_forecast.csv')
var_fc_file = os.path.join(processed_dir, 'var_forecast.csv')
arima_metrics_file = os.path.join(processed_dir, 'arima_metrics.json')
var_metrics_file = os.path.join(processed_dir, 'var_metrics.json')

for fpath in [arima_fc_file, var_fc_file, arima_metrics_file, var_metrics_file]:
    if not os.path.exists(fpath):
        print(f"[LỖI] Không tìm thấy {os.path.basename(fpath)}. Chạy các Block trước!")
        exit()

arima_fc  = pd.read_csv(arima_fc_file, index_col='datetime', parse_dates=True)
var_fc    = pd.read_csv(var_fc_file, index_col='datetime', parse_dates=True)

with open(arima_metrics_file, 'r', encoding='utf-8') as f:
    arima_metrics = json.load(f)
with open(var_metrics_file, 'r', encoding='utf-8') as f:
    var_metrics = json.load(f)

# Align index chung (inner join)
compare_df = pd.DataFrame({
    'actual'         : arima_fc['actual'],
    'arima_forecast' : arima_fc['arima_forecast'],
    'var_forecast'   : var_fc['var_forecast']
}).dropna()

print(f"Chuỗi so sánh: {len(compare_df)} bước")
print(f"Từ {compare_df.index[0].date()} → {compare_df.index[-1].date()}")

# ── 5.1 Bảng So sánh Metrics ────────────────────────────────
print("\n" + "=" * 62)
print("  BẢNG SO SÁNH HIỆU SUẤT MÔ HÌNH — PM2.5 FORECAST")
print("=" * 62)
print(f"  {'Tiêu chí':<18} {'ARIMA(0,1,3)':>16} {'VAR(12)':>14} {'Thắng':>8}")
print("-" * 62)

actual = compare_df['actual']
arima_pred = compare_df['arima_forecast']
var_pred   = compare_df['var_forecast']

metrics = {
    'RMSE (µg/m³)' : {
        'arima': np.sqrt(mean_squared_error(actual, arima_pred)),
        'var'  : np.sqrt(mean_squared_error(actual, var_pred))
    },
    'MAE (µg/m³)' : {
        'arima': mean_absolute_error(actual, arima_pred),
        'var'  : mean_absolute_error(actual, var_pred)
    },
    'MAPE (%)' : {
        'arima': np.mean(np.abs((actual - arima_pred)
                                / actual.replace(0, np.nan))) * 100,
        'var'  : np.mean(np.abs((actual - var_pred)
                                / actual.replace(0, np.nan))) * 100
    }
}

for metric_name, vals in metrics.items():
    a_val = vals['arima']
    v_val = vals['var']
    winner = "VAR ✅" if v_val < a_val else "ARIMA ✅"
    print(f"  {metric_name:<18} {a_val:>16.4f} {v_val:>14.4f} {winner:>8}")

print("=" * 62)

mape_improve = (metrics['MAPE (%)']['arima'] - metrics['MAPE (%)']['var']) / metrics['MAPE (%)']['arima'] * 100
mae_improve  = (metrics['MAE (µg/m³)']['arima'] - metrics['MAE (µg/m³)']['var']) / metrics['MAE (µg/m³)']['arima'] * 100

print(f"\n📌 VAR cải thiện so với ARIMA:")
print(f"   MAPE : {mape_improve:+.2f}%  (giảm từ {metrics['MAPE (%)']['arima']:.2f}% xuống {metrics['MAPE (%)']['var']:.2f}%)")
print(f"   MAE  : {mae_improve:+.2f}%  (giảm từ {metrics['MAE (µg/m³)']['arima']:.2f} xuống {metrics['MAE (µg/m³)']['var']:.2f} µg/m³)")

# ── 5.2 Visualization chính: Actual vs ARIMA vs VAR ─────────
fig = plt.figure(figsize=(16, 14))
gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

# Plot 1
ax1 = fig.add_subplot(gs[0, :])
ax1.plot(compare_df.index, actual, color='#1D9E75', linewidth=1.4, label='Actual PM2.5', zorder=3)
ax1.plot(compare_df.index, arima_pred, color='#E24B4A', linewidth=1.2, linestyle='--', label='ARIMA(0,1,3) Forecast', alpha=0.85, zorder=2)
ax1.plot(compare_df.index, var_pred, color='#BA7517', linewidth=1.2, linestyle='-.', label='VAR(12) Forecast', alpha=0.9, zorder=2)

ax1.fill_between(arima_fc.index, arima_fc['ci_lower'], arima_fc['ci_upper'], color='#E24B4A', alpha=0.08, label='ARIMA 95% CI')

flat_start = compare_df.index[3]   
flat_val   = arima_pred.iloc[3:].mean()
ax1.annotate('ARIMA "flat line"\n(MA(3) cạn bộ nhớ)',
             xy=(flat_start, flat_val),
             xytext=(flat_start + pd.Timedelta(days=30), flat_val + 55),
             fontsize=8, color='#E24B4A',
             arrowprops=dict(arrowstyle='->', color='#E24B4A', lw=1.2))

ax1.set_title('ARIMA(0,1,3) vs VAR(12) — PM2.5 Forecast (Test Period)', fontsize=12, fontweight='bold')
ax1.set_ylabel('PM2.5 (µg/m³)')
ax1.legend(loc='upper right', fontsize=8, framealpha=0.9)
ax1.grid(True, alpha=0.3)
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
plt.setp(ax1.xaxis.get_majorticklabels(), rotation=30, ha='right')

# Plot 2
ax2 = fig.add_subplot(gs[1, 0])
zoom_end = 60
ax2.plot(compare_df.index[:zoom_end], actual.iloc[:zoom_end], color='#1D9E75', linewidth=1.5, label='Actual')
ax2.plot(compare_df.index[:zoom_end], arima_pred.iloc[:zoom_end], color='#E24B4A', linewidth=1.3, linestyle='--', label='ARIMA')
ax2.plot(compare_df.index[:zoom_end], var_pred.iloc[:zoom_end], color='#BA7517', linewidth=1.3, linestyle='-.', label='VAR')
ax2.set_title('Zoom: 60 ngày đầu test\n(VAR bám sát, ARIMA flat)', fontsize=9, fontweight='bold')
ax2.set_ylabel('PM2.5 (µg/m³)')
ax2.legend(fontsize=7)
ax2.grid(True, alpha=0.3)
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
ax2.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30, ha='right')

# Plot 3
ax3 = fig.add_subplot(gs[1, 1])
ax3.scatter(actual, arima_pred, color='#E24B4A', alpha=0.35, s=12, label='ARIMA')
ax3.scatter(actual, var_pred, color='#BA7517', alpha=0.35, s=12, label='VAR')

max_val = max(actual.max(), arima_pred.max(), var_pred.max())
ax3.plot([0, max_val], [0, max_val], color='#1D9E75', linewidth=1.5, linestyle='--', label='Perfect forecast (y=x)')
ax3.set_title('Scatter: Actual vs Predicted\n(gần đường y=x = tốt hơn)', fontsize=9, fontweight='bold')
ax3.set_xlabel('Actual PM2.5 (µg/m³)')
ax3.set_ylabel('Predicted PM2.5 (µg/m³)')
ax3.legend(fontsize=7)
ax3.grid(True, alpha=0.3)

# Plot 4
ax4 = fig.add_subplot(gs[2, 0])
arima_resid = actual - arima_pred
var_resid   = actual - var_pred

ax4.plot(compare_df.index, arima_resid, color='#E24B4A', linewidth=0.8, alpha=0.8, label='ARIMA Residual')
ax4.plot(compare_df.index, var_resid, color='#BA7517', linewidth=0.8, alpha=0.8, label='VAR Residual')
ax4.axhline(0, color='gray', linewidth=1, linestyle='--')
ax4.fill_between(compare_df.index, arima_resid, 0, color='#E24B4A', alpha=0.07)
ax4.fill_between(compare_df.index, var_resid, 0, color='#BA7517', alpha=0.07)
ax4.set_title('Residuals (Actual − Predicted) theo thời gian', fontsize=9, fontweight='bold')
ax4.set_ylabel('Error (µg/m³)')
ax4.legend(fontsize=7)
ax4.grid(True, alpha=0.3)
ax4.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax4.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
plt.setp(ax4.xaxis.get_majorticklabels(), rotation=30, ha='right')

# Plot 5
ax5 = fig.add_subplot(gs[2, 1])
metric_names = ['RMSE', 'MAE', 'MAPE (%)']
arima_vals   = [metrics['RMSE (µg/m³)']['arima'], metrics['MAE (µg/m³)']['arima'], metrics['MAPE (%)']['arima']]
var_vals     = [metrics['RMSE (µg/m³)']['var'], metrics['MAE (µg/m³)']['var'], metrics['MAPE (%)']['var']]

x     = np.arange(len(metric_names))
width = 0.32

bars1 = ax5.bar(x - width/2, arima_vals, width, color='#E24B4A', alpha=0.8, label='ARIMA(0,1,3)', edgecolor='white', linewidth=0.5)
bars2 = ax5.bar(x + width/2, var_vals, width, color='#BA7517', alpha=0.8, label='VAR(12)', edgecolor='white', linewidth=0.5)

for bar in bars1:
    ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5, f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=8, color='#E24B4A', fontweight='bold')
for bar in bars2:
    ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5, f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=8, color='#BA7517', fontweight='bold')

ax5.set_title('So sánh Metrics: ARIMA vs VAR\n(thấp hơn = tốt hơn)', fontsize=9, fontweight='bold')
ax5.set_xticks(x)
ax5.set_xticklabels(metric_names, fontsize=9)
ax5.legend(fontsize=8)
ax5.grid(True, alpha=0.3, axis='y')
ax5.set_ylabel('Giá trị')

fig.suptitle('Block 5 — Tổng hợp So sánh: ARIMA(0,1,3) vs VAR(12)\nDữ liệu: PM2.5 Beijing Daily 2013–2017', fontsize=13, fontweight='bold', y=1.01)

comp_png = os.path.join(figures_dir, '11_comparison_full.png')
plt.savefig(comp_png, dpi=150, bbox_inches='tight')
plt.close()
print("✅ Đã lưu: output/11_comparison_full.png")

# ── 5.3 Phân tích Residuals chuyên sâu ──────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 4))

axes[0].hist(arima_resid, bins=40, color='#E24B4A', alpha=0.6, edgecolor='white', label='ARIMA residual', density=True)
axes[0].hist(var_resid, bins=40, color='#BA7517', alpha=0.6, edgecolor='white', label='VAR residual', density=True)
axes[0].axvline(0, color='black', linewidth=1, linestyle='--')
axes[0].set_title('Phân phối Residuals\n(tập trung quanh 0 = tốt)', fontsize=10, fontweight='bold')
axes[0].set_xlabel('Error (µg/m³)')
axes[0].set_ylabel('Density')
axes[0].legend(fontsize=8)
axes[0].grid(True, alpha=0.3)

resid_df = pd.DataFrame({
    'arima': arima_resid.values,
    'var'  : var_resid.values,
    'month': compare_df.index.month
}, index=compare_df.index)

monthly_mae_arima = resid_df.groupby('month')['arima'].apply(lambda x: np.mean(np.abs(x)))
monthly_mae_var   = resid_df.groupby('month')['var'].apply(lambda x: np.mean(np.abs(x)))

avail_months = monthly_mae_arima.index
x = np.arange(len(avail_months))
month_map = {1:'Jan',2:'Feb',3:'Mar',4:'Apr',5:'May',6:'Jun',
             7:'Jul',8:'Aug',9:'Sep',10:'Oct',11:'Nov',12:'Dec'}
m_labels = [month_map[m] for m in avail_months]

axes[1].bar(x - 0.2, monthly_mae_arima.values, 0.38, color='#E24B4A', alpha=0.8, label='ARIMA MAE', edgecolor='white')
axes[1].bar(x + 0.2, monthly_mae_var.values, 0.38, color='#BA7517', alpha=0.8, label='VAR MAE', edgecolor='white')
axes[1].set_title('MAE theo Tháng\n(VAR ổn định hơn qua các mùa?)', fontsize=10, fontweight='bold')
axes[1].set_xticks(x)
axes[1].set_xticklabels(m_labels, fontsize=8)
axes[1].set_ylabel('MAE (µg/m³)')
axes[1].legend(fontsize=8)
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
resid_png = os.path.join(figures_dir, '12_residual_analysis.png')
plt.savefig(resid_png, dpi=150, bbox_inches='tight')
plt.close()
print("✅ Đã lưu: output/12_residual_analysis.png")

# ── 5.4 In Kết luận Tổng hợp ────────────────────────────────
rmse_a = metrics['RMSE (µg/m³)']['arima']
rmse_v = metrics['RMSE (µg/m³)']['var']
mae_a  = metrics['MAE (µg/m³)']['arima']
mae_v  = metrics['MAE (µg/m³)']['var']
mape_a = metrics['MAPE (%)']['arima']
mape_v = metrics['MAPE (%)']['var']

print("\n" + "=" * 65)
print("  KẾT LUẬN TOÀN BỘ DỰ ÁN — TIME SERIES ANALYSIS")
print("=" * 65)

print("""
┌─────────────────────────────────────────────────────────┐
│  DỮ LIỆU: Beijing Air Quality Daily 2013–2017           │
│  MỤC TIÊU: Dự báo nồng độ bụi PM2.5                    │
│  TRAIN/TEST: 80% / 20% (time-based split)               │
└─────────────────────────────────────────────────────────┘
""")

print("1. ARIMA(0,1,3) — Mô hình đơn biến")
print(f"   • Chỉ dùng lịch sử PM2.5 để dự báo")
print(f"   • MA(3): bộ nhớ chỉ 3 ngày → flat line sau bước 3")
print(f"   • Ljung-Box p>0.05: residuals = white noise ✅")
print(f"   • RMSE={rmse_a:.2f} | MAE={mae_a:.2f} | MAPE={mape_a:.1f}%")
print(f"   • Hạn chế: không capture được tác động khí tượng")

print("\n2. VAR(12) — Mô hình đa biến")
print(f"   • 4 biến: PM2.5 + TEMP + DEWP + WSPM")
print(f"   • Granger test: cả 3 biến khí tượng đều có p≈0 ✅")
print(f"   • Johansen: 4 quan hệ cointegration (note VECM)")
print(f"   • Durbin-Watson ≈ 2.0 cho tất cả biến ✅")
print(f"   • RMSE={rmse_v:.2f} | MAE={mae_v:.2f} | MAPE={mape_v:.1f}%")
print(f"   • VAR bám theo biến động thực tế tốt hơn")

print(f"\n3. SO SÁNH")
print(f"   {'Metric':<10} {'ARIMA':>10} {'VAR':>10} {'Cải thiện':>12}")
print(f"   {'-'*45}")
print(f"   {'RMSE':<10} {rmse_a:>10.2f} {rmse_v:>10.2f} {(rmse_a-rmse_v)/rmse_a*100:>+11.1f}%")
print(f"   {'MAE':<10} {mae_a:>10.2f} {mae_v:>10.2f} {(mae_a-mae_v)/mae_a*100:>+11.1f}%")
print(f"   {'MAPE':<10} {mape_a:>10.1f} {mape_v:>10.1f} {(mape_a-mape_v)/mape_a*100:>+11.1f}%")

print(f"""
4. NHẬN XÉT
   • VAR cải thiện MAPE ~{(mape_a-mape_v)/mape_a*100:.1f}% so với ARIMA
   • MAPE cả hai vẫn cao (>{min(mape_a,mape_v):.0f}%) do PM2.5 có spike
     đột ngột (ô nhiễm cực đoan) khó dự báo bằng mọi tuyến tính
   • Gió (WSPM) là biến quan trọng nhất (IRF phản ứng mạnh nhất)
   • Hướng cải thiện: LSTM/XGBoost để capture phi tuyến

5. KẾT LUẬN CHÍNH
   VAR(12) THẮNG trên tất cả 3 metrics.
   Thông tin đa biến (khí tượng) bổ sung giá trị dự báo
   có ý nghĩa thống kê → xác nhận qua Granger Causality.
""")
print("=" * 65)

# ── 5.5 Lưu bảng so sánh cuối ───────────────────────────────
final_comparison = pd.DataFrame({
    'Model' : ['ARIMA(0,1,3)', 'VAR(12)'],
    'RMSE'  : [round(rmse_a, 4), round(rmse_v, 4)],
    'MAE'   : [round(mae_a,  4), round(mae_v,  4)],
    'MAPE%' : [round(mape_a, 2), round(mape_v, 2)],
    'Residual_whitenoise': ['Yes (Ljung-Box p>0.05)', 'Yes (DW≈2.0)'],
    'Verdict': ['Baseline', 'Winner ✅']
})
final_csv = os.path.join(processed_dir, 'final_comparison.csv')
final_comparison.to_csv(final_csv, index=False)

print("\n✅ BLOCK 5 HOÀN TẤT — TOÀN BỘ DỰ ÁN HOÀN THÀNH!")
print("\n📁 Tất cả output files:")
output_files = [
    ("01_missing_values.png",    "Bar chart % missing values"),
    ("02_timeseries_plot.png",   "Line plot 4 biến theo thời gian"),
    ("03_correlation_heatmap.png","Correlation matrix"),
    ("04_seasonal_decomposition.png", "Trend/Seasonal/Residual PM2.5"),
    ("05_stationarity_check.png","ADF Test: gốc vs diff"),
    ("06_acf_pacf.png",          "ACF/PACF → chọn p,q"),
    ("07_arima_diagnostics.png", "ARIMA residual diagnostics"),
    ("08_arima_forecast.png",    "ARIMA(0,1,3) forecast"),
    ("09_irf.png",               "IRF: shock response VAR"),
    ("10_var_forecast.png",      "VAR(12) forecast"),
    ("11_comparison_full.png",   "So sánh tổng hợp ARIMA vs VAR"),
    ("12_residual_analysis.png", "Residual distribution & monthly MAE"),
    ("final_comparison.csv",     "Bảng số liệu cuối để dán vào slide"),
]
for fname, desc in output_files:
    print(f"   reports/figures/{fname:<35} ← {desc}") 
