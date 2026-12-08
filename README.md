# VOYA Lab Web

Web tĩnh để thử nhận diện ngôn ngữ ký hiệu bằng camera hoặc video. MediaPipe trích xuất keypoint và model TFLite chạy bằng LiteRT ngay trong trình duyệt; hình ảnh và video thử nghiệm không gửi lên backend.

## Video demo

[![Xem video demo nhận diện và ghép câu](public/demo/preview.jpg)](https://voya-signbridge.github.io/GCN-Web/demo/test1.mp4)

Bấm vào ảnh để xem [video demo trên GitHub Pages](https://voya-signbridge.github.io/GCN-Web/demo/test1.mp4), hoặc [mở file MP4 trong repo](public/demo/test1.mp4). Đây là bản H.264/AAC đã nén từ `Lab/test1.mp4`; video chỉ minh họa giao diện, không phải mẫu đánh giá độ chính xác.

## Dữ liệu và ba model mới nhất

Ba model `pose8_20261208T051656Z` được huấn luyện trên [ViSignLanguage-Video](https://huggingface.co/datasets/star092304/ViSignLanguage-Video): **99 nhãn từ vựng**, gồm **1.644 clip train, 226 val và 226 test**. Dữ liệu đã được rà soát, sửa nhãn 3 clip và loại 2 clip. Tập được chia **theo clip**, nên một người ký hiệu có thể xuất hiện ở nhiều tập.

Mỗi clip được lấy đều thành **32 frame** trên khung 16:9. Mỗi frame có tọa độ x,y,z của **42 điểm hai tay** và x,y,độ hiện diện của **8 điểm thân trên**, tổng cộng **150 giá trị**. Luồng này dùng neo cổ tay 400 ms để hạn chế đổi nhầm tay giữa các frame.

| Model Pose8 | Test accuracy | Test macro-F1 |
| --- | ---: | ---: |
| VOYA HandGCN | 83,19% | 75,11% |
| HD-GCN | **84,96%** | **76,33%** |
| CTR-GCN | 82,30% | 72,79% |

Số liệu là **top 1 trên 226 clip test**, chưa áp dụng ngưỡng hiển thị 85%. Chúng được tính từ checkpoint TensorFlow đã xuất ra TFLite; sai khác logits giữa hai bản dưới `0,000006`. Kết quả camera thực tế còn phụ thuộc ánh sáng, góc quay và tốc độ lấy frame. Web vẫn cho chọn các phiên bản model cũ để so sánh.

## Tính năng web

- **Camera realtime:** xem khung xương hai tay, thêm 8 điểm thân trên khi chọn model Pose8; hiển thị top 3 và chỉ hiện nhãn lớn khi softmax top 1 vượt 85%.
- **Chọn model:** chuyển giữa VOYA HandGCN, HD-GCN, CTR-GCN và các phiên bản huấn luyện có trong `public/models/catalog.json`.
- **Hướng dẫn:** chọn nhãn để xem khung xương mẫu từ clip train được đúng model dự đoán chính xác với điểm top 1 cao nhất, đè lên camera; có nút tắt mẫu.
- **Ghép câu:** bật công tắc để thêm một thẻ cho mỗi lượt ký hiệu vượt 85%; xóa riêng từng thẻ hoặc xóa cả câu.
- **Thử bằng video:** tải video lên và chạy cùng model trong trình duyệt. File MP4 dùng codec `mp4v` có thể được chuyển sang H.264 tại thiết bị bằng FFmpeg WebAssembly.

## Chạy tại máy

```bash
npm ci
npm run dev
```

Mở `http://127.0.0.1:8768`. Camera cần quyền truy cập và HTTPS hoặc localhost. Model, nhãn và khung xương mẫu nằm trong `public/`; code huấn luyện và dataset gốc nằm ở các thư mục Lab bên cạnh repo web.
