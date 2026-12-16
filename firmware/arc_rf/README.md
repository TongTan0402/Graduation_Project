# Random Forest trên XIAO ESP32-S3

Bản thử dùng Random Forest 80 cây từ `ArcCode/ARC/Modules/model_rf_time_convert.c`. Bộ trích đặc trưng dựa trên `hpfilter.c`, `time_features.c`, `fft.c` và luồng xử lý trong `Core/Src/freertos.c` của dự án STM32. Bảng mô hình đi kèm trong `main/rf_data.inc`.

- D0/GPIO1 thu ADC1 12 bit ở 10 kHz, với suy hao 12 dB. D1/GPIO2 điều khiển LED ngoài kích mức thấp.
- Bộ lọc FIR có 113 hệ số. Cửa sổ gồm 4.096 mẫu với bước trượt 512 mẫu. Vector mô hình gồm 5 đặc trưng thời gian và 127 đặc trưng phổ.
- Firmware lấy trung bình điểm RF mỗi 10.240 mẫu (1,024 giây). LED sáng nếu điểm **lớn hơn 0,50** và tắt nếu điểm bằng hoặc thấp hơn ngưỡng. Nhóm đầu tiên có 13 cửa sổ. Các nhóm tiếp theo có 20 cửa sổ.
- USB Serial ở 115200 hiển thị điểm trung bình, ngưỡng và trạng thái LED cho mỗi nhóm.

Biên dịch từ thư mục này bằng `pio run -e xiao_esp32s3`. Nạp bằng `pio run -e xiao_esp32s3 -t upload --upload-port COM3`, thay cổng nếu cần.

Để tạo lại bảng mô hình, chạy `python generate_rf.py <thư-mục-Modules-STM32> main`. Tệp `validate.cpp` là chương trình kiểm tra trên PC, liên kết với `rf_pipeline.cpp` và đối tượng C biên dịch từ `model_rf_time_convert.c` gốc. Chương trình so điểm bảng cây gọn với model C trên cùng các vector đặc trưng.

Trong hai lượt ADC đã lưu khi không tải và khi ấm đang đun ở ổ `no_arc`, mỗi lượt có 7 nhóm hoàn chỉnh và không nhóm nào vượt 0,50. Sau khi nạp bản 50%, log trên bo ghi nhận một nhóm đạt 0,513. Điều kiện tải ở thời điểm đó chưa được xác minh.
