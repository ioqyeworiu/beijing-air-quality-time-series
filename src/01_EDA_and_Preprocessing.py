# ============================================================
# BLOCK 0: SETUP & LOAD DATA
# ============================================================
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose

# ── Cấu hình chung ──────────────────────────────────────────
plt.rcParams['figure.figsize'] = (14, 5)
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3
RANDOM_STATE = 42

# Lấy đường dẫn của folder project (2 levels up from src/)
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── 0.1 Đọc & gộp 12 file CSV ───────────────────────────────
# glob tìm tất cả file CSV trong thư mục data/raw/
csv_dir = os.path.join(PROJECT_DIR, 'data', 'raw')
csv_files = glob.glob(os.path.join(csv_dir, '*.csv'))
print(f"Tìm thấy {len(csv_files)} file CSV: {[os.path.basename(f) for f in csv_files]}")

if len(csv_files) == 0:
    print(f"\n[⚠️ CẢNH BÁO] Không tìm thấy dữ liệu CSV nào trong thư mục:\n{csv_dir}")
    print("Bạn vui lòng tải dataset từ Kaggle và giải nén 12 file CSV vào thư mục này nhé!\n")
    exit()

# Đọc từng file và gộp thành 1 DataFrame duy nhất
df_raw = pd.concat(
    [pd.read_csv(f) for f in csv_files],
    ignore_index=True
)
print(f"\nShape sau khi gộp: {df_raw.shape}")   # Expected: (~420,768 rows × 18 cols)
print(df_raw.dtypes)

# ── 0.2 Parse datetime & drop cột rác ───────────────────────
# Tạo cột datetime từ 4 cột riêng lẻ (year, month, day, hour)
df_raw['datetime'] = pd.to_datetime(
    df_raw[['year', 'month', 'day', 'hour']]
)

# Drop các cột không cần thiết:
DROP_COLS = ['No', 'year', 'month', 'day', 'hour', 'wd', 'RAIN', 'PRES']
df_raw.drop(columns=DROP_COLS, inplace=True)

# Set datetime làm index
df_raw.set_index('datetime', inplace=True)
print(f"\nDataFrame sau khi drop: {df_raw.columns.tolist()}")

# ── 0.3 Average tất cả trạm (chuẩn cộng đồng) ───────────────
# Thay vì chọn 1 trạm → lấy trung bình toàn bộ để giảm bias cục bộ
df_hourly = (
    df_raw
    .drop(columns=['station'])       # bỏ cột tên trạm trước khi mean
    .groupby(level=0)                # group theo datetime index
    .mean()
)
print(f"\nShape hourly (average all stations): {df_hourly.shape}")
print(df_hourly.head())


# ============================================================
# BLOCK 1: TIỀN XỬ LÝ & EDA
# ============================================================

# ── 1.1 Kiểm tra Missing Values ─────────────────────────────
print("\n" + "=" * 50)
print("MISSING VALUES ANALYSIS")
print("=" * 50)

missing = df_hourly.isnull().sum()
missing_pct = (missing / len(df_hourly) * 100).round(2)
missing_report = pd.DataFrame({
    'Missing Count': missing,
    'Missing %': missing_pct
}).sort_values('Missing %', ascending=False)

print(missing_report)

# Tạo folder reports/figures để lưu biểu đồ thay cho 'output'
figures_dir = os.path.join(PROJECT_DIR, 'reports', 'figures')
os.makedirs(figures_dir, exist_ok=True)

# Visualize missing pattern
fig, ax = plt.subplots(figsize=(10, 4))
missing_pct[missing_pct > 0].plot(kind='bar', ax=ax, color='#E24B4A', edgecolor='white')
ax.set_title('Missing Values per Feature (%)', fontsize=13, fontweight='bold')
ax.set_ylabel('Missing %')
ax.set_xlabel('')
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '01_missing_values.png'), dpi=150)
plt.close() # Thay vì plt.show() làm script chặn lại

# ── 1.2 Xử lý Missing Values ────────────────────────────────
# Dùng linear interpolation thay vì mean/ffill:
df_hourly.interpolate(method='linear', limit_direction='both', inplace=True)

# Drop NaN còn sót
df_hourly.dropna(inplace=True)

# Xử lý giá trị âm vật lý (PM2.5 < 0 là lỗi cảm biến)
for col in ['PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3']:
    neg_count = (df_hourly[col] < 0).sum()
    if neg_count > 0:
        print(f"  Clip {neg_count} giá trị âm trong cột [{col}]")
    df_hourly[col] = df_hourly[col].clip(lower=0)

print(f"\nShape sau interpolation & clip: {df_hourly.shape}")
print(f"Missing values còn lại: {df_hourly.isnull().sum().sum()}")

# ── 1.3 Chọn 4 biến cho bài toán & Resample về Daily ────────
FEATURES = ['PM2.5', 'TEMP', 'DEWP', 'WSPM']
df_hourly = df_hourly[FEATURES]

# Resample hourly → daily mean
df_daily = df_hourly.resample('D').mean()
df_daily.dropna(inplace=True)

print(f"\nShape sau resample về daily: {df_daily.shape}")
print(f"Thời gian: {df_daily.index[0].date()} → {df_daily.index[-1].date()}")
print("\nBasic statistics:")
print(df_daily.describe().round(2))

# ── 1.4 EDA — Line Plot 4 biến ──────────────────────────────
fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
colors = ['#E24B4A', '#378ADD', '#1D9E75', '#BA7517']
titles = [
    'PM2.5 (µg/m³) — Nồng độ bụi mịn',
    'TEMP (°C) — Nhiệt độ',
    'DEWP (°C) — Điểm sương (proxy độ ẩm)',
    'WSPM (m/s) — Tốc độ gió'
]

for ax, col, color, title in zip(axes, FEATURES, colors, titles):
    ax.plot(df_daily.index, df_daily[col], color=color, linewidth=0.8, alpha=0.85)
    ax.set_ylabel(col, fontsize=10)
    ax.set_title(title, fontsize=10, fontweight='bold')
    if col == 'PM2.5':
        ax.axhline(y=75, color='red', linestyle='--', linewidth=1,
                   label='WHO Unhealthy threshold (75 µg/m³)')
        ax.legend(fontsize=8)

axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
plt.xticks(rotation=30, ha='right')
fig.suptitle('Beijing Air Quality — Daily Average (2013–2017)',
             fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '02_timeseries_plot.png'), dpi=150, bbox_inches='tight')
plt.close()

# ── 1.5 EDA — Correlation Heatmap ───────────────────────────
fig, ax = plt.subplots(figsize=(6, 5))
corr_matrix = df_daily.corr()

mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

sns.heatmap(
    corr_matrix,
    annot=True,
    fmt='.2f',
    cmap='RdYlGn',
    center=0,
    vmin=-1, vmax=1,
    square=True,
    linewidths=0.5,
    ax=ax,
    cbar_kws={'shrink': 0.8}
)
ax.set_title('Correlation Matrix — Daily Features', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '03_correlation_heatmap.png'), dpi=150)
plt.close()

# In ra nhận xét tự động
print("\nNhận xét tương quan với PM2.5:")
for col in ['TEMP', 'DEWP', 'WSPM']:
    r = corr_matrix.loc['PM2.5', col]
    direction = "thuận" if r > 0 else "nghịch"
    strength = "mạnh" if abs(r) > 0.5 else ("vừa" if abs(r) > 0.3 else "yếu")
    print(f"  PM2.5 ↔ {col}: r = {r:.3f} → tương quan {direction}, {strength}")

# ── 1.6 EDA — Seasonal Decomposition của PM2.5 ──────────────
decomp = seasonal_decompose(
    df_daily['PM2.5'],
    model='additive',
    period=365,
    extrapolate_trend='freq'
)

fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
components = {
    'Observed (Raw)': decomp.observed,
    'Trend': decomp.trend,
    'Seasonal (Yearly pattern)': decomp.seasonal,
    'Residual': decomp.resid
}
colors_decomp = ['#378ADD', '#1D9E75', '#BA7517', '#888780']

for ax, (label, series), color in zip(axes, components.items(), colors_decomp):
    ax.plot(series.index, series.values, color=color, linewidth=0.9)
    ax.set_ylabel(label, fontsize=9)
    ax.set_title(label, fontsize=10, fontweight='bold')

axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
plt.xticks(rotation=30, ha='right')
fig.suptitle('Seasonal Decomposition — PM2.5 Daily (Additive, period=365)',
             fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(figures_dir, '04_seasonal_decomposition.png'), dpi=150, bbox_inches='tight')
plt.close()

# ── 1.7 Lưu DataFrame sạch để dùng ở các block tiếp theo ────
processed_dir = os.path.join(PROJECT_DIR, 'data', 'processed')
os.makedirs(processed_dir, exist_ok=True)
output_csv = os.path.join(processed_dir, 'df_daily_clean.csv')

df_daily.to_csv(output_csv)
print("\n✅ Block 1 hoàn tất!")
print(f"   DataFrame sạch đã lưu → {output_csv}")
print(f"   Shape: {df_daily.shape}")
print(f"   Columns: {df_daily.columns.tolist()}")

