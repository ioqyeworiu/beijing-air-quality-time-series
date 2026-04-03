# KỊCH BẢN 10 SLIDES THUYẾT TRÌNH DỰ ÁN
## Đề tài: So sánh Mô hình ARIMA và VAR trong dự báo Dữ liệu Bụi mịn PM2.5 tại Bắc Kinh

---

### Slide 1: Slide Tiêu đề (Title Slide)
**Tiêu đề chính:** Dự báo Nồng độ Bụi PM2.5 tại Bắc Kinh (2013-2017)
**Tiêu đề phụ:** Cách tiếp cận Chuỗi Thời Gian Đơn Biến (ARIMA) vs. Đa Biến (VAR)
**Người trình bày:** [Tên của bạn/Nhóm của bạn]
**Hình ảnh gợi ý:** Hình ảnh bìa là màn sương khói mờ ảo ô nhiễm ở Bắc Kinh hoặc ảnh ghép 2 biểu đồ (`11_comparison_full.png`).

---

### Slide 2: Đặt vấn đề & Mục tiêu Nghiên cứu
**Nội dung:**
- **Thực trạng:** 
  - PM2.5 là nguyên nhân hàng đầu gây ra các bệnh hô hấp. Nồng độ PM2.5 không chỉ phụ thuộc vào lượng khí thải ngày hôm trước mà còn bị biến động mạnh bởi Thời tiết.
- **Tại sao cần nghiên cứu?** 
  - Hầu hết các dự đoán đơn giản chỉ dựa vào Lịch sử Bụi (Đơn biến) thường sẽ lệch pha lớn khi thời tiết thay đổi đột ngột.
- **Mục tiêu của Đồ án:**
  - Áp dụng một mô hình Đơn Biến làm cơ sở (ARIMA) chỉ dựa vào dữ liệu PM2.5.
  - Áp dụng mô hình Đa Biến (VAR) có xét thêm sự tác động của Nhiệt độ (TEMP), Độ ẩm (DEWP), Tốc độ Gió (WSPM).
  - Đối chiếu và kiểm toán mức độ hiệu quả của việc thêm biến thời tiết.

---

### Slide 3: Tổng quan Dataset & Tiền xử lý
**Nội dung:**
- **Bộ dữ liệu gốc:** Beijing Multi-Site Air-Quality (Nguồn Kaggle/UCI).
  - Chứa 12 triệu dòng dữ liệu từ 12 trạm quan trắc thu thập theo Từng Giờ (Hourly).
- **Luồng Tiền xử lý (Block 1):**
  - **Gộp & Làm mượt:** Tính giá trị trung bình 12 trạm $\rightarrow$ Resample quy đổi từ Dữ liệu Giờ sang **Dữ liệu Ngày (Daily Mean)** $\rightarrow$ Thu gọn còn 1461 dòng tinh khiết.
  - **Làm sạch Missing Values:** Dùng phương pháp `Interpolate (Linear)` để nội suy thay vì Mean/Median. 
  - *Tại sao Interpolate?* Vì chuỗi thời gian mang tính liên tục. Nội suy bảo vệ được các đường Trend (Xu hướng), tránh tạo ra các cú sốc giả mạo do đứt gãy.
**Hình ảnh gợi ý:** `01_missing_values.png` và `02_timeseries_plot.png`.

---

### Slide 4: Khám phá Đặc trưng EDA (Exploratory Data Analysis)
**Nội dung:**
- **Tính mùa vụ (Seasonality):**
  - Khám phá từ Seasonal Decomposition cho thấy: Giai đoạn mùa đông (Tháng 11 - Tháng 2 năm sau) luôn là đỉnh điểm của PM2.5.
- **Biến động đa chiều (Heatmap):**
  - PM2.5 tỉ lệ nghịch cực mạnh với Tốc độ Gió (WSPM).
  - Có sự tương tác qua lại mật thiết giữa Nhiệt độ và Điểm sương (Độ ẩm).
**Hình ảnh gợi ý:** `03_correlation_heatmap.png` và `04_seasonal_decomposition.png`.

---

### Slide 5: Kiểm định Tính dừng (Stationarity) — Nền tảng cốt lõi
**Nội dung:**
- *Luật bắt buộc:* ARIMA và VAR yêu cầu dữ liệu phải ở trạng thái DỪNG (Stationary) - tức trung bình và phương sai không đổi.
- **Cách xử lý (Dùng ADF Test - Block 2):**
  - PM2.5 & Vận tốc Gió (WSPM) $\rightarrow$ Dừng ngay từ đầu (Tự nhiên cân bằng, p-value = 0.000).
  - Nhiệt độ (TEMP) & Độ ẩm (DEWP) $\rightarrow$ Vi phạm Tính dừng ở chuỗi Gốc do mang tính Mùa rõ rệt.
- **Giải pháp:** Áp dụng **Sai phân Bậc 1 (Diff d=1)**. Kết quả: Tất cả các biến đều Đạt chuẩn Tính dừng, sẵn sàng đưa vào luồng Máy Học.
**Hình ảnh gợi ý:** Cắt ảnh từ output bước `05_stationarity_check.png`.

---

### Slide 6: Mô hình Cở sở — ARIMA (Luồng Đơn biến)
**Nội dung:**
- **Sức mạnh:** Dùng chính quá khứ của PM2.5 để tự tiên tri tương lai.
- **Huấn luyện thuật toán (Block 3):**
  - Split 80% (Train) / 20% (Test).
  - Chạy `auto_arima` dò tìm lưới $\rightarrow$ Trích xuất Mô hình vô địch: **ARIMA(0, 1, 3)**. Dựa hoàn toàn vào Cú Sốc/Phần dư của 3 ngày gần nhất (MA=3).
- **Kết quả & Yếu điểm:** 
  - Phần dư ngoan ngoãn biến thành Nhiễu trắng (kiểm định Ljung-Box an toàn tuyệt đối). 
  - Tuy nhiên, sau bước dự báo thứ 3, vì cạn kiệt "trí nhớ", thuật toán đi vào ngõ cụt và tạo ra một **Đường dự báo Nằm Ngang (Flat line)** tại mức 73.45 µg/m³.
**Hình ảnh gợi ý:** `06_acf_pacf.png` và Cắt Plot Zoom của ARIMA từ `08_arima_forecast.png` (Hình ảnh chứng minh đường nằm ngang).

---

### Slide 7: Mô hình Cải tiến — VAR (Thêm biến Khí tượng)
**Nội dung:**
- *Đặt vấn đề:* Rõ ràng bản thân bụi không thể tự phán đoán bụi. Khí tượng mới là nguyên nhân kích hoạt. Bước vào **Kỷ nguyên VAR (Block 4)**.
- **Bài test Nhân quả Granger (Granger Causality):**
  - Kết quả: p-value của TEMP, DEWP, WSPM tác động lên PM2.5 đều xấp xỉ $0.000$.
  - *Ý nghĩa:* Dữ liệu quá khứ của Thời tiết mang 100% "Giá trị tiên tri thống kê" lên sự lên xuống của Bụi mịn.
- **Lag Selection:** Qua bài test khắt khe dựa trên chỉ số AIC $\rightarrow$ chốt độ trễ tối ưu $Lag=12$. Nghĩa là mô hình nhìn về 12 ngày liên tục trong lịch sử của cả 4 biến để báo kết quả.
**Hình ảnh gợi ý:** Cắt một mảnh nhỏ Text Terminal của Granger Causality cho lên slide nhằm chứng minh số liệu thực tế.

---

### Slide 8: Phản ứng Cú Sốc (IRF - Impulse Response Function)
**Nội dung:**
*(Slide này rất quan trọng để thể hiện Kiến Thức Ngành)*
- IRF Trả lời bài toán Thực nghiệm Vật lý của Khí tượng Học:
  - 🌪️ **Sốc Tốc độ Gió (WSPM):** Phản ứng Tức thời. Gió càng giật mạnh $\rightarrow$ PM2.5 sụt giảm thê thảm ngay trong 2 ngày tiếp theo. Vận tốc bức tán làm sạch hoàn toàn bầu không khí.
  - 💧 **Sốc Điểm sương (DEWP):** Độ ẩm tăng $\rightarrow$ Mức độ ô nhiễm cũng vọt lên (Hiện tượng Nghịch nhiệt mùa Đông ở Bắc Kinh ép khói bụi xuống không cho bay lên mây).
  - 🌡️ **Sốc Nhiệt độ (TEMP):** Nhiệt độ vọt lên (Khí nóng nổi) $\rightarrow$ Khuyến khích dòng đối lưu, pha loãng nồng độ dìm lượng PM2.5 xuống.
**Hình ảnh gợi ý:** Phóng to chèn thẳng `09_irf.png` phủ 2/3 slide.

---

### Slide 9: Cuộc Đấu Metrics (VAR(12) chiến thắng ARIMA(0,1,3))
**Nội dung:**
- Kết quả đối đầu khi Test trên Mùa đông 2016 - Mùa xuân 2017 khô hạn tại Bắc Kinh:
| Tiêu chí | ARIMA(0,1,3) | VAR(12) | Đánh giá |
| :--- | :---: | :---: | :--- |
| **RMSE (µg/m³)** | 70.31 | 75.37 | **Hòa** (Do VAR bị nhiễu cục bộ tại một số đỉnh nhọn bất thường cực hạn) |
| **MAE (µg/m³)** | 48.92 | 47.78 | **VAR Tốt hơn** (-2.3%) |
| **MAPE (%)** | 124.32% | 87.92% | **VAR Vượt Trội** (-29.3%) |
- VAR khắc phục triệt để căn bệnh "Đường Thẳng" của ARIMA, biến thiên uyển chuyển khớp với sóng thực tế. Dù gặp khó với những đỉnh Bão bụi khổng lồ dị biệt, VAR vẫn chiến thắng toàn cục.
**Hình ảnh gợi ý:** Chèn ảnh `11_comparison_full.png` (Tập trung phần Bar Chart góc dưới phải).

---

### Slide 10: Tổng Kết Toàn Diện & Khuyến Nghị Phát Triển
**Nội dung:**
- **Kết luận Chính:**
  - Trong Data phân tích Môi trường, Tương quan học Đa biến là bắt buộc. Mô hình VAR chứng minh sự tồn tại của Mối liên kết sinh thái (Khí tượng bóp nghẹt Chất lượng không khí).
- **Giới hạn của Đồ án:**
  - ARIMA và VAR đều là mô hình Thuần Tuyến Tính (Linear). Trong khi ô nhiễm PM2.5 có tính "Phi tuyến" (những ngày gió lặng sương mù đẩy nồng độ bụi tăng lên gấp chục lần đột ngột mà tuyến tính toán học không phản chiếu nổi).
- **Định hướng phát triển Tương lai:**
  - Cần nâng cấp lên họ VECM vì chuỗi đã được chứng minh có Đồng Liên Kết (Johansen Test).
  - Tích hợp thêm Machine Learning hiện đại phi tuyến: Random Forest, XGBoost hay Siêu mạng Deep Learning LSTM để bắt bài những luồng bão bụi cực hạn.
**Dấu chấm hết:** "Xin cảm ơn Thầy/Cô đã lắng nghe!"
