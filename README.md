# ☁️ Beijing PM2.5 Time Series Forecasting (ARIMA vs VAR)

Dự án phân tích và dự báo chuỗi thời gian nồng độ bụi mịn PM2.5 tại Bắc Kinh (2013-2017), tiến hành so sánh chuyên sâu giữa hai phương pháp học thống kê là Đơn biến (ARIMA) và Đa biến (VAR). 

> **Lưu ý:** Dữ liệu gốc Kaggle nặng hàng chục MB (nằm trong `data/raw/`) đã được Git Ignore để tối ưu dung lượng kho lưu trữ.

## 🗂 Cấu trúc Dự án
- `data/processed/` : Dữ liệu sau Data Cleaning, Resampling và file .csv / .json chứa metric rớt ra sau khi chạy thuật toán.
- `src/` : Toàn bộ mã nguồn Python.
- `reports/figures/` : 12 tấm ảnh biểu đồ EDA, CĐ dư thừa, IRF và So sánh model.
- `reports/presentation_slides.md`: Kịch bản thuyết trình chi tiết.
- `team_assignment.md` : Workflow chuẩn và phân chia tác vụ.

## 🚀 Luồng 5 Bước (Blocks)
1. **[01_EDA_and_Preprocessing]**: Gom 12 trạm, lấy chuẩn Daily Mean, dùng Interpolate lấp khuyết chắp vá, giải phẫu biến thiên Mùa và Tương quan Nhiệt/Ẩm/Gió.
2. **[02_Stationarity_Test]**: Thực hiện ADF Test, tìm ra sai phân `d=1` để biến các chuỗi khí tượng thành Chuỗi dừng (Stationarity).
3. **[03_ARIMA]**: Auto_ARIMA nhận diện PM2.5 tuân theo ARIMA(0,1,3). Huấn luyện và dự báo dài hạn (Flat line).
4. **[04_VAR]**: Vận hành Granger Causality & Johansen Cointegration Test. Build mô hình hồi quy đa biến VAR(12). Xuất biểu đồ phân tích xung lực IRF theo vật lý khí quyển.
5. **[05_Comparison]**: Khẳng định sự áp đảo về Metrics của VAR (-29.3% sai số MAPE), vạch trần điểm yếu của ARIMA.

## 🛠 Cài đặt & Sử dụng Trải nghiệm
Bạn cần có Python 3.10+ trên máy tính, chạy lần lượt theo tuần tự các lệnh sau trong Terminal (khuyến nghị dùng môi trường ảo):

```bash
# 1. Cài đặt các thư viện lõi
pip install -r requirements.txt

# 2. Bạn phải có data raw bỏ vào /data/raw (Ví dụ: PRSA_Data_Aotizhongxin_20130301-20170228.csv,...)
# 3. Kích hoạt chạy từ Block 1 đến 5:
python src/01_EDA_and_Preprocessing.py
python src/02_Stationarity_Test.py
python src/03_ARIMA.py
python src/04_VAR.py
python src/05_Comparison.py
```
