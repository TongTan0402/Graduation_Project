# Nhận diện hồ quang trực tiếp với HGB20

Firmware dành cho Seeed Studio XIAO ESP32-S3. ADC1 thu một kênh liên tục bằng bộ lấy mẫu phần cứng và DMA ở 10 kHz. Mô hình nhận số đếm ADC 12 bit từ mạch điều hòa tín hiệu dòng điện. HGB20 dùng bộ lọc thông cao 25 Hz một chiều, cửa sổ 1.100 mẫu, bước 500 mẫu và ngưỡng 0,482282013 của cấu hình lọc một chiều. Suy luận chạy tại chỗ.

## Kết nối mặc định

| Chân trên XIAO | GPIO | Kết nối |
|---|---:|---|
| D0/A0 | 1 | Đầu ra analog đã điều hòa của mạch cảm biến dòng, kênh ADC1 |
| D1/A1 | 2 | LED ngoài kích mức cao. Với LED rời, nối GPIO qua điện trở hạn dòng 330 Ω đến anode, cathode về GND |
| GND | | Mass tham chiếu phía hạ áp của mạch điều hòa đã cách ly và mass LED |

Dùng đầu ra analog phía hạ áp đã cách ly. Duy trì điện áp phân cực và độ lợi của mạch đo đã dùng khi tạo dữ liệu. Kiểm tra dải điện áp trước khi nối ADC. Đầu vào ADC cần nằm trong dải đo ứng với suy hao 12 dB và trong giới hạn chân của ESP32-S3. Đổi chân, suy hao hoặc mức kích LED trong [board_config.hpp](main/board_config.hpp). Xác nhận mức điện áp đầu ra và loại LED thực tế trước khi nạp và chạy trên hệ. [Sơ đồ chân Seeed](https://wiki.seeedstudio.com/xiao_esp32s3_getting_started/) · [ADC liên tục ESP32-S3](https://docs.espressif.com/projects/esp-idf/en/v5.5/esp32s3/api-reference/peripherals/adc_continuous.html)

## Trạng thái cảnh báo

LED tắt khi firmware khởi tạo. Ba cửa sổ Arc liên tiếp làm LED sáng, bộ đếm bão hòa ở 3 khi Arc tiếp tục. Cửa sổ Normal đầu tiên tắt LED và đưa bộ đếm về 0. Mỗi lần bật lại cần ba cửa sổ Arc liên tiếp mới. Firmware không thiết lập thời gian giữ sáng tối thiểu. Khi mất luồng ADC hoặc phát hiện tràn bộ đệm, firmware tắt LED, bỏ mẫu tồn và khởi tạo lại cả bộ lọc lẫn cửa sổ từ chuỗi mẫu mới. LED tắt trong trường hợp này là trạng thái khởi tạo, chưa có đủ mẫu để nhận diện.

## Build và kiểm tra trên bo

```powershell
pio run -e xiao_esp32s3
```

Chạy lệnh từ thư mục `firmware/arc_detector`. Sau khi đã xác nhận đúng bo và cách đấu chân, dùng `pio run -e xiao_esp32s3 -t upload` để nạp từ PlatformIO. Chương trình ghi cấu hình chân và lỗi khởi động lại qua USB Serial/JTAG ở chế độ monitor. Kiểm tra trên bo với tín hiệu analog đã điều hòa để xác nhận dải số đếm, nhịp thu và trạng thái LED. Giá trị thời gian đo được từ benchmark phát lại không thay thế cho phép đo trực tiếp từ ADC đến LED.

Thư mục `core/` là bản chụp của lõi suy luận từng dùng trong phép phát lại HGB20. Mã ứng dụng mới ở `main/` dùng chế độ `OnlineModel::tree` của lõi này.
