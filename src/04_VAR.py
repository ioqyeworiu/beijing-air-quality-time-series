# ============================================================
# BLOCK 4: VAR — MULTIVARIATE FORECAST
# ============================================================
import os
import json
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

warnings.filterwarnings('ignore')

from statsmodels.tsa.stattools           import grangercausalitytests, coint
from statsmodels.tsa.vector_ar.var_model import VAR
from statsmodels.tsa.vector_ar.vecm      import coint_johansen
from statsmodels.stats.stattools         import durbin_watson
from sklearn.metrics                     import mean_squared_error, mean_absolute_error

# Lấy đường dẫn của folder project
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
processed_dir = os.path.join(PROJECT_DIR, 'data', 'processed')
figures_dir = os.path.join(PROJECT_DIR, 'reports', 'figures')

# ── Load dữ liệu ────────────────────────────────────────────
input_csv = os.path.join(processed_dir, 'df_daily_clean.csv')
if not os.path.exists(input_csv):
    print(f"[LỖI] Không tìm thấy file {input_csv}. Vui lòng chạy EDA trước!")
    exit()

df_daily = pd.read_csv(input_csv, index_col='datetime', parse_dates=True)

FEATURES = ['PM2.5', 'TEMP', 'DEWP', 'WSPM']
print(f"Loaded: {df_daily.shape}")

# ── 4.1 Granger Causality Test ───────────────────────────────
print("\n" + "=" * 60)
print("  GRANGER CAUSALITY TEST")
print("  (Kiểm định: TEMP/DEWP/WSPM có giúp dự báo PM2.5?)")
print("=" * 60)

MAX_LAG_GRANGER = 5  
granger_results = {}

for var in ['TEMP', 'DEWP', 'WSPM']:
    print(f"\n── {var} → PM2.5 ──────────────────────────────")

    test_data = df_daily[['PM2.5', var]].dropna()
    gc_result = grangercausalitytests(
        test_data,
        maxlag=MAX_LAG_GRANGER,
        verbose=False          
    )

    lag_pvals = {}
    for lag in range(1, MAX_LAG_GRANGER + 1):
        f_stat  = gc_result[lag][0]['ssr_ftest'][0]
        p_val   = gc_result[lag][0]['ssr_ftest'][1]
        lag_pvals[lag] = {'F': round(f_stat, 4), 'p': round(p_val, 6)}

        sig = "✅ Reject H₀" if p_val < 0.05 else "❌ Fail to reject"
        print(f"   Lag {lag}: F={f_stat:.4f}, p={p_val:.6f}  → {sig}")

    min_p   = min(v['p'] for v in lag_pvals.values())
    granger_results[var] = {
        'lag_pvals'    : lag_pvals,
        'min_p'        : min_p,
        'is_causal'    : min_p < 0.05
    }
    conclusion = "CÓ quan hệ nhân quả Granger ✅" if min_p < 0.05 \
                 else "KHÔNG có quan hệ nhân quả ❌"
    print(f"   Min p-value = {min_p:.6f} → {conclusion}")

# Tổng kết
print("\n" + "=" * 60)
print("  TỔNG HỢP GRANGER CAUSALITY")
print("=" * 60)
valid_vars = ['PM2.5']   # PM2.5 luôn có trong VAR
for var, res in granger_results.items():
    status = "→ ĐƯA VÀO VAR ✅" if res['is_causal'] else "→ CÂN NHẮC BỎ ⚠"
    print(f"  {var:6s}: min p={res['min_p']:.6f}  {status}")
    if res['is_causal']:
        valid_vars.append(var)

print(f"\n📌 Biến đưa vào VAR: {valid_vars}")

# ── 4.2 Johansen Cointegration Test ─────────────────────────
print("\n" + "=" * 60)
print("  JOHANSEN COINTEGRATION TEST")
print("  (Kiểm định: các chuỗi có đồng liên kết dài hạn?)")
print("=" * 60)

coint_data = df_daily[valid_vars].dropna()

johansen_result = coint_johansen(
    coint_data,
    det_order=0,
    k_ar_diff=4
)

print(f"\n{'Rank (r)':<12} {'Trace Stat':>12} {'CV 95%':>12} {'Kết luận':>20}")
print("-" * 60)

trace_stats = johansen_result.lr1       
crit_vals   = johansen_result.cvt       
n_vars      = len(valid_vars)

coint_rank = 0
for r in range(n_vars):
    ts  = trace_stats[r]
    cv  = crit_vals[r, 1]               
    result = "Reject H₀ ✅" if ts > cv else "Fail to reject ❌"
    if ts > cv:
        coint_rank += 1
    print(f"  r ≤ {r:<6}  {ts:>12.4f}  {cv:>12.4f}  {result:>20}")

print(f"\n📌 Số quan hệ cointegration phát hiện: {coint_rank}")
if coint_rank == 0:
    print("   → KHÔNG có cointegration → Dùng VAR trên chuỗi DIFF ✅")
    use_vecm = False
else:
    print("   → CÓ cointegration → Về lý thuyết nên dùng VECM")
    print("   → Bài này vẫn dùng VAR(diff) cho đơn giản (note trong report)")
    use_vecm = True

# ── 4.3 Lag Selection ────────────────────────────────────────
print("\n" + "=" * 60)
print("  LAG ORDER SELECTION")
print("=" * 60)

# Dùng chuỗi DIFF (stationary) để fit VAR
df_diff = df_daily[valid_vars].diff().dropna()

split_idx   = int(len(df_diff) * 0.8)
train_diff  = df_diff.iloc[:split_idx]
test_diff   = df_diff.iloc[split_idx:]

train_level = df_daily.loc[train_diff.index, valid_vars]
test_level  = df_daily.loc[test_diff.index, valid_vars]

print(f"Train diff: {len(train_diff)} ngày")
print(f"Test  diff: {len(test_diff)}  ngày")

var_selector = VAR(train_diff)
lag_order_result = var_selector.select_order(maxlags=15)

print(f"\n{'Lag':>6} {'AIC':>14} {'BIC':>14} {'HQIC':>14} {'FPE':>14}")
print("-" * 65)

ics = lag_order_result.ics   
for lag_i in range(16):
    aic_v  = ics['aic'][lag_i]
    bic_v  = ics['bic'][lag_i]
    hqic_v = ics['hqic'][lag_i]
    fpe_v  = ics['fpe'][lag_i]
    print(f"  {lag_i:>4}  {aic_v:>14.4f}  {bic_v:>14.4f}  {hqic_v:>14.4f}  {fpe_v:>14.6f}")

best_lag_aic  = lag_order_result.aic
best_lag_bic  = lag_order_result.bic
best_lag_hqic = lag_order_result.hqic
best_lag      = best_lag_aic          

print(f"\n📌 Lag tối ưu theo AIC  : {best_lag_aic}")
print(f"   Lag tối ưu theo BIC  : {best_lag_bic}")
print(f"   Lag tối ưu theo HQIC : {best_lag_hqic}")
print(f"\n✅ Sử dụng lag = {best_lag} (theo AIC) để fit VAR")

# ── 4.4 Fit VAR Model ────────────────────────────────────────
print(f"\n{'='*60}")
print(f"  FIT VAR({best_lag}) MODEL")
print(f"{'='*60}")

var_model  = VAR(train_diff)
var_result = var_model.fit(maxlags=best_lag, ic=None)

print(var_result.summary())

dw_stats = durbin_watson(var_result.resid)
print("\nDurbin-Watson Statistics per variable:")
for var_name, dw in zip(valid_vars, dw_stats):
    quality = "✅ Tốt" if 1.5 <= dw <= 2.5 else "⚠ Kiểm tra lại"
    print(f"  {var_name:8s}: DW = {dw:.4f}  {quality}")

# ── 4.5 Forecast trên tập Test ───────────────────────────────
n_forecast = len(test_diff)

lag_order_values = var_result.k_ar
seed_values = train_diff.values[-lag_order_values:]

forecast_diff = var_result.forecast(
    y    = seed_values,
    steps= n_forecast
)
forecast_diff_df = pd.DataFrame(
    forecast_diff,
    index  = test_diff.index,
    columns= valid_vars
)

# ── Inverse differencing để ra giá trị thực ──────────────────
last_train_level = train_level.iloc[-1]   

forecast_level_df = forecast_diff_df.cumsum() + last_train_level.values
forecast_level_df.index = test_level.index

print(f"\nForecast {n_forecast} bước (level space):")
print(forecast_level_df[['PM2.5']].head(10).round(2))

# ── 4.6 Metrics đánh giá VAR (PM2.5) ────────────────────────
actual_pm25   = test_level['PM2.5']
forecast_pm25 = forecast_level_df['PM2.5']

actual_pm25, forecast_pm25 = actual_pm25.align(forecast_pm25, join='inner')

rmse_var = np.sqrt(mean_squared_error(actual_pm25, forecast_pm25))
mae_var  = mean_absolute_error(actual_pm25, forecast_pm25)
mape_var = np.mean(
    np.abs((actual_pm25 - forecast_pm25) / actual_pm25.replace(0, np.nan))
) * 100

print("\n" + "=" * 50)
print(f"  VAR({best_lag}) — Kết quả đánh giá (PM2.5)")
print("=" * 50)
print(f"  RMSE : {rmse_var:.4f}  µg/m³")
print(f"  MAE  : {mae_var:.4f}  µg/m³")
print(f"  MAPE : {mape_var:.2f}  %")
print("=" * 50)

var_metrics = {
    'model': f'VAR({best_lag})',
    'RMSE' : round(float(rmse_var), 4),
    'MAE'  : round(float(mae_var),  4),
    'MAPE' : round(float(mape_var), 2)
}

# ── 4.7 Impulse Response Function (IRF) ──────────────────────
irf = var_result.irf(periods=20)   

fig, axes = plt.subplots(1, len(valid_vars), figsize=(16, 4))
shock_colors = {
    'PM2.5': '#E24B4A',
    'TEMP' : '#378ADD',
    'DEWP' : '#1D9E75',
    'WSPM' : '#BA7517'
}
for i, shock_var in enumerate(valid_vars):
    ax = axes[i]

    impulse_idx  = valid_vars.index(shock_var)
    response_idx = valid_vars.index('PM2.5')

    irf_vals = irf.irfs[:, response_idx, impulse_idx]
    periods  = np.arange(len(irf_vals))

    lower = irf.stderr_cov[:, response_idx, impulse_idx] * (-1.96) + irf_vals \
            if hasattr(irf, 'stderr_cov') else irf_vals * 0
    upper = irf.stderr_cov[:, response_idx, impulse_idx] * 1.96 + irf_vals \
            if hasattr(irf, 'stderr_cov') else irf_vals * 0

    ax.plot(periods, irf_vals,
            color=shock_colors[shock_var], linewidth=2, label='IRF')
    ax.fill_between(periods, lower, upper,
                    color=shock_colors[shock_var], alpha=0.15)
    ax.axhline(0, color='gray', linewidth=0.8, linestyle='--')
    ax.set_title(f'Shock: {shock_var} → PM2.5',
                 fontsize=9, fontweight='bold')
    ax.set_xlabel('Ngày sau cú sốc')
    ax.set_ylabel('Response PM2.5' if i == 0 else '')
    ax.grid(True, alpha=0.3)

fig.suptitle('Impulse Response Function (IRF) — Phản ứng của PM2.5\n'
             'với cú sốc 1 độ lệch chuẩn từ mỗi biến',
             fontsize=11, fontweight='bold', y=1.05)
plt.tight_layout()

irf_png = os.path.join(figures_dir, '09_irf.png')
plt.savefig(irf_png, dpi=150, bbox_inches='tight')
plt.close()

print("\n📌 Đọc kết quả IRF:")
print("   Shock PM2.5 → PM2.5 : PM2.5 tăng rồi tự phân rã về 0")
print("   Shock TEMP  → PM2.5 : Nhiệt độ tăng → PM2.5 giảm (phân tán)")
print("   Shock DEWP  → PM2.5 : Độ ẩm tăng → PM2.5 tăng (nghịch nhiệt)")
print("   Shock WSPM  → PM2.5 : Gió mạnh → PM2.5 giảm nhanh (phát tán)")

# ── 4.8 Visualization: Actual vs VAR Forecast ────────────────
arima_csv = os.path.join(processed_dir, 'arima_forecast.csv')

fig, axes = plt.subplots(2, 1, figsize=(14, 9))

# Plot 1: Toàn bộ chuỗi + VAR forecast
ax1 = axes[0]
ax1.plot(train_level.index, train_level['PM2.5'], color='#378ADD', linewidth=0.7, label='Train data', alpha=0.7)
ax1.plot(actual_pm25.index, actual_pm25, color='#1D9E75', linewidth=1.2, label='Actual (test)', alpha=0.9)
ax1.plot(forecast_pm25.index, forecast_pm25, color='#BA7517', linewidth=1.5, linestyle='--', label=f'VAR({best_lag}) Forecast')
ax1.axvline(x=test_level.index[0], color='gray', linewidth=1.2, linestyle=':', label='Train/Test split')
ax1.set_title(f'VAR({best_lag}) — PM2.5 Forecast (Full view)', fontsize=11, fontweight='bold')
ax1.set_ylabel('PM2.5 (µg/m³)')
ax1.legend(loc='upper left', fontsize=8)
ax1.grid(True, alpha=0.3)
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=6))

# Plot 2: Zoom Test — So sánh ARIMA vs VAR
ax2 = axes[1]
ax2.plot(actual_pm25.index, actual_pm25, color='#1D9E75', linewidth=1.5, label='Actual PM2.5', alpha=0.9)

if os.path.exists(arima_csv):
    arima_fc = pd.read_csv(arima_csv, index_col='datetime', parse_dates=True)
    if 'arima_forecast' in arima_fc.columns:
        ax2.plot(arima_fc.index, arima_fc['arima_forecast'], color='#E24B4A', linewidth=1.3, linestyle='--', label=f'ARIMA(0,1,3) Forecast', alpha=0.85)

ax2.plot(forecast_pm25.index, forecast_pm25, color='#BA7517', linewidth=1.3, linestyle='--', label=f'VAR({best_lag}) Forecast', alpha=0.85)

ax2.set_title(
    f'Test Period — ARIMA vs VAR({best_lag})\n'
    f'VAR: RMSE={rmse_var:.2f} | MAE={mae_var:.2f} | MAPE={mape_var:.1f}%',
    fontsize=10, fontweight='bold'
)
ax2.set_ylabel('PM2.5 (µg/m³)')
ax2.set_xlabel('Ngày')
ax2.legend(loc='upper left', fontsize=8)
ax2.grid(True, alpha=0.3)
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=2))

plt.tight_layout()

var_fc_png = os.path.join(figures_dir, '10_var_forecast.png')
plt.savefig(var_fc_png, dpi=150, bbox_inches='tight')
plt.close()

# ── 4.9 Lưu kết quả ─────────────────────────────────────────
var_forecast_df = pd.DataFrame({
    'actual'       : actual_pm25,
    'var_forecast' : forecast_pm25
})
vf_csv = os.path.join(processed_dir, 'var_forecast.csv')
var_forecast_df.to_csv(vf_csv)

vm_json = os.path.join(processed_dir, 'var_metrics.json')
with open(vm_json, 'w', encoding='utf-8') as f:
    json.dump(var_metrics, f, indent=2, ensure_ascii=False)

print("\n✅ Block 4 hoàn tất!")
print(f"   Model   : VAR({best_lag})")
print(f"   Biến    : {valid_vars}")
print(f"   RMSE    : {rmse_var:.4f} µg/m³")
print(f"   MAE     : {mae_var:.4f} µg/m³")
print(f"   MAPE    : {mape_var:.2f} %")
print(f"\n   Files saved:")
print(f"   → {irf_png}")
print(f"   → {var_fc_png}")
print(f"   → {vf_csv}")
print(f"   → {vm_json}")
