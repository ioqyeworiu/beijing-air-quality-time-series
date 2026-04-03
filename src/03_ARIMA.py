# ============================================================
# BLOCK 3: ARIMA — UNIVARIATE FORECAST (PM2.5)
# ============================================================
import os
import json
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

warnings.filterwarnings('ignore')

from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools   import acf, pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox
from pmdarima                    import auto_arima
from sklearn.metrics             import mean_squared_error, mean_absolute_error

# Lấy đường dẫn của folder project
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
processed_dir = os.path.join(PROJECT_DIR, 'data', 'processed')
figures_dir = os.path.join(PROJECT_DIR, 'reports', 'figures')

# ── Load dữ liệu ────────────────────────────────────────────
input_csv = os.path.join(processed_dir, 'df_daily_clean.csv')
if not os.path.exists(input_csv):
    print(f"[LỖI] Không tìm thấy file {input_csv}.")
    exit()

df_daily = pd.read_csv(input_csv, index_col='datetime', parse_dates=True)

series_pm25 = df_daily['PM2.5']   # chuỗi gốc (dùng để train ARIMA)
print(f"Chuỗi PM2.5: {len(series_pm25)} observations")
print(f"Range: {series_pm25.index[0].date()} → {series_pm25.index[-1].date()}")

# ── 3.1 Train / Test Split (80 / 20) ────────────────────────
split_idx = int(len(series_pm25) * 0.8)
train = series_pm25.iloc[:split_idx]
test  = series_pm25.iloc[split_idx:]

print(f"\nTrain: {len(train)} ngày | {train.index[0].date()} → {train.index[-1].date()}")
print(f"Test : {len(test)}  ngày | {test.index[0].date()}  → {test.index[-1].date()}")

# ── 3.2 ACF / PACF Plot trên chuỗi SAI PHÂN (d=1) ──────────
train_diff = train.diff().dropna()

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
plot_acf(
    train_diff, lags=40, alpha=0.05, ax=axes[0], color='#378ADD', title=''
)
axes[0].set_title('ACF — ΔPM2.5 (sai phân bậc 1)\n→ Đọc tham số q (MA order)',
                  fontsize=10, fontweight='bold')
axes[0].set_xlabel('Lag (ngày)')
axes[0].set_ylabel('Autocorrelation')
axes[0].axhline(0, color='gray', linewidth=0.8)

plot_pacf(
    train_diff, lags=40, alpha=0.05, method='ywm', ax=axes[1], color='#1D9E75', title=''
)
axes[1].set_title('PACF — ΔPM2.5 (sai phân bậc 1)\n→ Đọc tham số p (AR order)',
                  fontsize=10, fontweight='bold')
axes[1].set_xlabel('Lag (ngày)')
axes[1].set_ylabel('Partial Autocorrelation')
axes[1].axhline(0, color='gray', linewidth=0.8)

for ax in axes:
    ax.grid(True, alpha=0.3)
    ax.axvline(x=1, color='#E24B4A', linewidth=1, linestyle=':', alpha=0.6, label='Lag 1')
    ax.legend(fontsize=8)

fig.suptitle('ACF & PACF Analysis — ΔPM2.5 Daily', fontsize=13, fontweight='bold')
plt.tight_layout()

acf_png = os.path.join(figures_dir, '06_acf_pacf.png')
plt.savefig(acf_png, dpi=150, bbox_inches='tight')
plt.close()

print("\n📌 Hướng dẫn đọc ACF/PACF:")
print("   PACF cắt tại lag 1-2 → AR order p ≈ 1 hoặc 2")
print("   ACF  tắt dần (decay) → MA order q ≈ 1")
print("   → Ứng viên thủ công: ARIMA(1,1,1) hoặc ARIMA(2,1,1)")
print("   → auto_arima sẽ xác nhận tham số tối ưu ở bước tiếp theo")

# ── 3.3 auto_arima — Tìm (p,d,q) Tối Ưu ────────────────────
print("\n" + "="*55)
print("  AUTO ARIMA — Tìm tham số (p,d,q) tối ưu")
print("="*55)
print("⏳ Đang grid search auto_arima... (mất ~30-60 giây)\n")

auto_model = auto_arima(
    train,
    d=1,                  
    start_p=0, max_p=4,   
    start_q=0, max_q=4,   
    seasonal=False,        
    information_criterion='aic',   
    stepwise=True,         
    trace=True,            
    error_action='ignore', 
    suppress_warnings=True,
    n_fits=50              
)

print(f"\n{'='*55}")
print(f"  ✅ Model tốt nhất: ARIMA{auto_model.order}")
print(f"  AIC  = {auto_model.aic():.4f}")
print(f"  BIC  = {auto_model.bic():.4f}")
print(f"{'='*55}")
print(auto_model.summary())

# Lưu tham số tối ưu
best_order = auto_model.order   # tuple (p, d, q)
p, d, q = best_order
print(f"\n📌 Sẽ dùng ARIMA({p},{d},{q}) cho bước huấn luyện")

# ── 3.4 Fit ARIMA Model (statsmodels) ───────────────────────
print(f"\nFitting ARIMA({p},{d},{q}) trên {len(train)} observations...")

arima_model = ARIMA(
    train,
    order=(p, d, q)
    # Bỏ trend='c' vì d>0 sẽ gây lỗi triệt tiêu hằng số
)
arima_result = arima_model.fit()

print(arima_result.summary())

# ── 3.5 Kiểm tra Residuals (Model Diagnostics) ──────────────
fig = arima_result.plot_diagnostics(figsize=(14, 8))
fig.suptitle(f'ARIMA({p},{d},{q}) — Residual Diagnostics',
             fontsize=12, fontweight='bold', y=1.01)
plt.tight_layout()

diag_png = os.path.join(figures_dir, '07_arima_diagnostics.png')
plt.savefig(diag_png, dpi=150, bbox_inches='tight')
plt.close()

lb_test = acorr_ljungbox(arima_result.resid, lags=[10, 20], return_df=True)
print("\nLjung-Box Test on Residuals:")
print(lb_test)
print("→ p-value > 0.05: residuals là white noise ✅ (model đủ tốt)")
print("→ p-value < 0.05: còn pattern trong residuals ❌ (cần tăng p hoặc q)")

# ── 3.6 Forecast trên tập Test ──────────────────────────────
n_forecast = len(test)

forecast_obj  = arima_result.get_forecast(steps=n_forecast)
forecast_mean = forecast_obj.predicted_mean          
forecast_ci   = forecast_obj.conf_int(alpha=0.05)   

forecast_mean.index = test.index
forecast_ci.index   = test.index

print(f"\nForecast {n_forecast} bước:")
print(forecast_mean.head(10).round(2))

# ── 3.7 Tính Metrics Đánh Giá ───────────────────────────────
rmse = np.sqrt(mean_squared_error(test, forecast_mean))
mae  = mean_absolute_error(test, forecast_mean)
mape = np.mean(np.abs((test - forecast_mean) / test.replace(0, np.nan))) * 100

print("\n" + "="*45)
print(f"  ARIMA({p},{d},{q}) — Kết quả đánh giá")
print("="*45)
print(f"  RMSE : {rmse:.4f}  µg/m³")
print(f"  MAE  : {mae:.4f}  µg/m³")
print(f"  MAPE : {mape:.2f}  %")
print("="*45)

arima_metrics = {'model': f'ARIMA({p},{d},{q})',
                 'RMSE': round(float(rmse), 4),
                 'MAE' : round(float(mae), 4),
                 'MAPE': round(float(mape), 2)}
print(f"\n📌 Lưu metrics: {arima_metrics}")

# ── 3.8 Visualization: Actual vs Forecast ───────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 9))

# ---- Plot 1: Toàn bộ chuỗi + forecast ----
ax1 = axes[0]
ax1.plot(train.index, train, color='#378ADD', linewidth=0.8, label='Train data', alpha=0.8)
ax1.plot(test.index, test, color='#1D9E75', linewidth=1.2, label='Actual (test)', alpha=0.9)
ax1.plot(forecast_mean.index, forecast_mean, color='#E24B4A', linewidth=1.5, linestyle='--', label=f'ARIMA({p},{d},{q}) Forecast')
ax1.fill_between(
    forecast_ci.index,
    forecast_ci.iloc[:, 0],
    forecast_ci.iloc[:, 1],
    color='#E24B4A', alpha=0.12, label='95% Confidence Interval'
)
ax1.axvline(x=test.index[0], color='gray', linestyle=':', linewidth=1.5,
            label='Train/Test split')
ax1.set_title(f'ARIMA({p},{d},{q}) — PM2.5 Forecast (Full view)', fontsize=11, fontweight='bold')
ax1.set_ylabel('PM2.5 (µg/m³)')
ax1.legend(loc='upper left', fontsize=8)
ax1.grid(True, alpha=0.3)
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=6))

# ---- Plot 2: Zoom vào tập Test ----
ax2 = axes[1]
ax2.plot(test.index, test, color='#1D9E75', linewidth=1.5, label='Actual PM2.5', alpha=0.9)
ax2.plot(forecast_mean.index, forecast_mean, color='#E24B4A', linewidth=1.5, linestyle='--', label=f'ARIMA({p},{d},{q}) Forecast')
ax2.fill_between(
    forecast_ci.index,
    forecast_ci.iloc[:, 0],
    forecast_ci.iloc[:, 1],
    color='#E24B4A', alpha=0.15, label='95% Confidence Interval'
)
ax2.set_title(
    f'Zoom vào Test Period — RMSE={rmse:.2f} | MAE={mae:.2f} | MAPE={mape:.1f}%',
    fontsize=11, fontweight='bold'
)
ax2.set_ylabel('PM2.5 (µg/m³)')
ax2.set_xlabel('Ngày')
ax2.legend(loc='upper left', fontsize=8)
ax2.grid(True, alpha=0.3)
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=2))

plt.tight_layout()

forecast_png = os.path.join(figures_dir, '08_arima_forecast.png')
plt.savefig(forecast_png, dpi=150, bbox_inches='tight')
plt.close()

# ── 3.9 Lưu kết quả để dùng ở Block 5 (So sánh) ────────────
forecast_df = pd.DataFrame({
    'actual'       : test,
    'arima_forecast': forecast_mean,
    'ci_lower'     : forecast_ci.iloc[:, 0],
    'ci_upper'     : forecast_ci.iloc[:, 1]
})
fc_csv = os.path.join(processed_dir, 'arima_forecast.csv')
forecast_df.to_csv(fc_csv)

metrics_json = os.path.join(processed_dir, 'arima_metrics.json')
with open(metrics_json, 'w', encoding='utf-8') as f:
    json.dump(arima_metrics, f, indent=2, ensure_ascii=False)

print("\n✅ Block 3 hoàn tất!")
print(f"   Model     : ARIMA({p},{d},{q})")
print(f"   RMSE      : {rmse:.4f} µg/m³")
print(f"   MAE       : {mae:.4f} µg/m³")
print(f"   MAPE      : {mape:.2f} %")
print(f"\n   Files saved:")
print(f"   → {acf_png}")
print(f"   → {diag_png}")
print(f"   → {forecast_png}")
print(f"   → {fc_csv}")
print(f"   → {metrics_json}")
