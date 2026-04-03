# 🗺️ TEAM ASSIGNMENT: Beijing Air-Quality PM2.5 Forecast (ARIMA vs VAR)
**Role:** Data Scientist / Time Series Analyst (1-Person Team)

## 📌 Khởi tạo Dự án (Project Setup)
- [ ] Task 0.1: Cấu trúc thư mục dự án (data/, notebooks/, reports/, src/).
- [ ] Task 0.2: Cài đặt và thiết lập môi trường (`requirements.txt`, virtual environment).
- [ ] Task 0.3: Tải dữ liệu "Beijing Multi-Site Air-Quality Dataset" về thư mục `data/raw/`.

## 🔷 Giai đoạn 1: Tiền xử lý & Khám phá dữ liệu (Block 0 & Block 1)
**Mục tiêu:** Đưa 12 file raw CSV thành 1 file daily sạch sẽ, ổn định phục vụ cho chuỗi thời gian.
- [ ] Task 1.1 (Block 0): Load 12 file CSV, merge thành 1 DataFrame duy nhất.
- [ ] Task 1.2 (Block 0): Parse datetime, set index, Group by theo thời gian (Average tất cả các trạm).
- [ ] Task 1.3 (Block 1.3): Drop các biến không dùng (`No`, `wd`, `RAIN`, `PRES`).
- [ ] Task 1.4 (Block 1.1 & 1.2): Kiểm tra và xử lý missing values (Dùng `interpolate(method='linear', limit_direction='both')`, sau đó `dropna()`).
- [ ] Task 1.5 (Block 1.5): Xử lý Outlier (Clip các giá trị âm của PM2.5 về 0: `clip(lower=0)`).
- [ ] Task 1.6 (Block 1.4): Resample dữ liệu về theo ngày (`Daily Mean`) và `dropna()` để làm sạch noise.
- [ ] Task 1.7 (Block 1.6): Thực hiện EDA (Vẽ Line plot biểu diễn, Correlation Heatmap, Seasonal Decomposition cho PM2.5).

## 🔷 Giai đoạn 2: Kiểm định Dữ liệu (Block 2)
**Mục tiêu:** Xác định tính dừng của các chuỗi thời gian, tìm tham số sai phân $d$.
- [ ] Task 2.1: Thực hiện kiểm định ADF Test cho từng biến.
- [ ] Task 2.2: Nếu non-stationary, thực hiện sai phân bậc 1 (Differencing).
- [ ] Task 2.3: Thực hiện ADF Test lại sau chuỗi khác biệt và xác định tham số `d` chuẩn cho ARIMA/VAR. Plot so sánh chuỗi gốc - sai phân.

## 🔷 Giai đoạn 3: Phân tích và Dự báo đơn biến với ARIMA (Block 3)
**Mục tiêu:** Xây dựng mô hình ARIMA cho chuỗi PM2.5 đơn biến.
- [ ] Task 3.1: Vẽ đồ thị ACF và PACF để nhận diện một số tham số thủ công $p, q$.
- [ ] Task 3.2: Dùng `pmdarima.auto_arima` để tìm tự động $(p, d, q)$ tối ưu dựa theo tiêu chí AIC/BIC.
- [ ] Task 3.3: Split Train / Test tập dữ liệu (Tỷ lệ 80/20).
- [ ] Task 3.4: Train mô hình ARIMA(p,d,q) tối ưu và tính toán dự báo trên tập test.
- [ ] Task 3.5: Đánh giá mô hình bằng RMSE, MAE, MAPE và vẽ biểu đồ kết quả (Actual vs Predicted).

## 🔷 Giai đoạn 4: Phân tích và Dự báo đa biến với VAR (Block 4)
**Mục tiêu:** Chạy mô hình VAR dựa trên quan hệ đồng thời của PM2.5 với TEMP, DEWP, WSPM.
- [ ] Task 4.1: Chạy Granger Causality Test để kiểm định xem TEMP/DEWP/WSPM có ảnh hưởng đến PM2.5 không.
- [ ] Task 4.2: Thực hiện Cointegration Test (Johansen) để kiểm tra các chuỗi có đồng liên kết không (Mở rộng sang VECM nếu cần).
- [ ] Task 4.3: Chọn chiều trễ (lag) tối ưu cho VAR thông qua `VAR.select_order()` dựa vào AIC/BIC/HQIC.
- [ ] Task 4.4: Tương tự như ARIMA: Train/Test Split (80/20), Fit VAR(lag), và Forecast dự báo cho PM2.5.
- [ ] Task 4.5: Residual Diagnostics test Durbin-Watson Test (phát hiện autocorrelation) & Plot Impulse Response Function (IRF).

## 🔷 Giai đoạn 5: So sánh & Kết luận (Block 5)
**Mục tiêu:** Đưa ra đánh giá toàn trình, mô hình nào hoạt động tốt nhất.
- [ ] Task 5.1: Xây dựng bảng so sánh các metrics (RMSE, MAE, MAPE) giữa 2 mô hình ARIMA và VAR.
- [ ] Task 5.2: Vẽ trực quan hóa sự khác biệt giữa Actual Data vs ARIMA Forecast vs VAR Forecast trên cùng 1 biểu đồ chart.
- [ ] Task 5.3: Kết luận tại sao mô hình này lại ưu việt hơn trong ngữ cảnh này. Đóng gói report rút ra.
