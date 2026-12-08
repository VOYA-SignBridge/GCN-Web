# VOYA Lab Web

Web tĩnh để thử các model TFLite bằng camera. MediaPipe trích xuất keypoint, LiteRT chạy suy luận trong trình duyệt; không cần backend và không gửi video lên server.

## Cấu trúc

- `index.html`, `app.js`, `app.css`, `guide.js`, `guide.css`, `sentence.js`, `sentence.css`, `preprocess.js`, `video-preprocess.js`, `video-upload.css`: giao diện và tiền xử lý.
- `public/models/`: `catalog.json` và các bộ `model.tflite`, `labels.json`, `model_info.json`.
- `public/guides/`: khung xương mẫu cho tab Hướng dẫn, theo từng phiên bản model.
- `public/vendor/`: MediaPipe Hands cho bảng chữ cái; `public/mediapipe-tasks/`: Hand Landmarker và Pose Landmarker cho ViSign; `public/litert-wasm/`: LiteRT Wasm.
- `.github/workflows/deploy.yml`: build và triển khai GitHub Pages từ nhánh `main`.

`node_modules/` và `dist/` được bỏ qua bởi Git. Checkpoint, dataset và code huấn luyện không nằm trong repo web.

## Kết quả ViSign trên tập test

Web giữ cả lượt ViSign **32 frame** cũ (`tflite_20261207T094716Z_visign32_suite`) và lượt mới dùng **neo cổ tay 400 ms** (`tflite_20261207T193642Z_visign32_suite`). Cả hai được đánh giá bằng file **TFLite** trên cùng 226 clip test, sau khi trích xuất keypoint offline:

| Model 32 frame | Bản cũ accuracy / macro-F1 | Bản neo tay accuracy / macro-F1 |
| --- | ---: | ---: |
| VOYA HandGCN | 64,60% / 47,21% | 66,81% / 53,28% |
| HD-GCN | 77,88% / 62,19% | 77,43% / 62,69% |
| CTR-GCN | 76,55% / 62,01% | 76,55% / 63,84% |

Lượt **Pose8** (`pose8_20261208T051656Z`) giữ 42 điểm tay và thêm 8 điểm thân trên ở 32 mốc. Kết quả trên cùng 226 clip test:

| Model | Test accuracy | Test macro-F1 |
| --- | ---: | ---: |
| VOYA HandGCN + Pose8 | 83,19% | 75,11% |
| HD-GCN + Pose8 | **84,96%** | **76,33%** |
| CTR-GCN + Pose8 | 82,30% | 72,79% |

Các số này là đánh giá TensorFlow của checkpoint được xuất TFLite; sai khác logits TensorFlow–TFLite tối đa dưới `0,000006`. Pose8 dùng 1.644 clip train, còn số đo bản cũ lấy từ pipeline trước đó; chỉ xem chênh lệch như kết quả của **cả pipeline**, chưa quy hết cho riêng 8 điểm pose. Web trích Pose bằng cùng model Lite và chuẩn hóa vai như lúc train. Camera realtime vẫn có thể khác video offline về thời điểm lấy mẫu và tốc độ xử lý.

Trên **1.646 clip train gốc**, nếu chỉ tính đúng khi top 1 **>85%** và trùng nhãn thật, kết quả là:

| Model 32 frame | Đúng / toàn train | Accuracy theo ngưỡng | Clip bị ẩn (≤85%) | Nhầm dù >85% |
| --- | ---: | ---: | ---: | ---: |
| VOYA HandGCN | 850/1.646 | 51,64% | 790 | 6 |
| HD-GCN | 1.410/1.646 | 85,66% | 235 | 1 |
| CTR-GCN | 1.370/1.646 | 83,23% | 276 | 0 |

Clip bị ẩn cũng tính sai trong cột accuracy theo ngưỡng. Đây là điểm trên **train của lượt cũ**, không dùng để ước lượng hiệu quả với video mới. Lượt neo tay mới dùng bản ViSign32 đã kiểm duyệt, sửa 3 nhãn và loại 2 clip.

Web chọn số frame và cách gán tay theo `model_info.json`: với ViSign32, camera bắt đầu khi thấy tay, thu 30 mốc theo thời gian rồi lấy đều thành 32. Các mốc tạm không thấy tay được giữ dưới dạng tọa độ 0 như dữ liệu train; nếu dưới 18/32 mốc thấy tay, web báo thiếu dữ liệu và không dự đoán. Mục cửa sổ dữ liệu hiển thị FPS camera, FPS lấy mẫu, thời gian MediaPipe và số mốc thấy tay. Trong dữ liệu neo tay, 778/1.644 clip train và 107/226 clip test có mốc trống; phép lấy 30 rồi mở rộng thành 32 khớp chính xác 1.624/1.624 clip train và 224/224 clip test gốc dài 30 frame. Video tải lên được lấy 32 mốc trên toàn clip. Bản 60 frame vẫn dùng cách thu cũ. Camera ViSign và video upload dùng cùng model MediaPipe Tasks Hand Landmarker đã dùng khi trích xuất tập train và ánh xạ ảnh gốc vào khung 16:9. Camera bảng chữ cái giữ MediaPipe Hands cũ của VOYA. Cách chọn thời điểm bắt đầu thu 30 mốc realtime và cách trình duyệt giải mã video vẫn có thể khác clip huấn luyện.

Model `tflite_20261205T221930Z_visign_voya_handgcn` nhận diện 99 từ. Trên 226 mẫu test: accuracy **69,03%**, macro-F1 **54,62%**. Theo từng hàng của ma trận nhầm lẫn, **37/99 từ đạt recall 100%** (mọi mẫu test của từ đó được dự đoán đúng):

| Đúng / tổng mẫu test | Từ |
| --- | --- |
| 4/4 | Áp dụng, Ăn mừng, Chân, Nghe, Nhà, Trưa |
| 3/3 | Bệnh viện, Chiều, Hy sinh, Khóc, Lây bệnh, Mời vào, Nặng, Nghỉ ngơi, Nhìn, Nhớ, Nói xấu, Ô tô, San sẻ, Đâu, Đầu |
| 2/2 | Bế mạc, Giúp, Hôm nay, Họ, Phỏng vấn, Tối, Xin phép |
| 1/1 | Ban ngày, Bạn thân, Bộ y tế, Chào, Chấp nhận, Khẩu trang, Thăm, Uống, Xe đạp |

Đây là **recall trên tập test của từng từ**, không phải độ chính xác 100% của model hay cam kết khi dùng camera. Chỉ 20/37 từ trên cũng đạt precision 100%; các từ `1/1` cần thêm mẫu test để đánh giá tin cậy hơn. Số liệu lấy từ `metrics.json` của đúng run trên và phản ánh đánh giá TensorFlow của checkpoint đã xuất ra TFLite.

## Chạy tại máy

```bash
npm ci
npm run dev
```

Mở `http://127.0.0.1:8768`. Chế độ `?selftest=1` thử một lượt suy luận TFLite không cần camera. Camera cần HTTPS hoặc localhost và quyền truy cập của người dùng.

Để thử một video chứa một từ, chọn model rồi chọn file ở mục **Thử bằng video** và bấm **Phân tích video**. Trình duyệt lấy 32 hoặc 60 mốc theo model trên toàn clip, nhận diện tối đa hai tay và hiển thị top 3. Video không rời thiết bị. Video upload dùng cùng file `hand_landmarker.task` như bước tạo tập train; số liệu test trong `metrics.json` được tính trên keypoint offline và không bao gồm sai khác do trình duyệt giải mã video.

Tab **Hướng dẫn** liệt kê các nhãn của model đang chọn. Chọn một nhãn để mở camera với khung xương mẫu màu hồng chuyển động đè lên hình; khung xương và dự đoán của người dùng vẫn chạy bình thường. Bấm **Tắt hướng dẫn** để bỏ mẫu. Với model ViSign, mỗi mẫu lấy từ clip train được chính model đó dự đoán đúng với điểm softmax top 1 cao nhất. Nhãn chưa có clip train dự đoán đúng sẽ không chọn được. Các model bảng chữ cái cũ chưa có video nguồn tương ứng để xuất mẫu theo cách này.

Bật **Ghép câu** dưới camera để thêm mỗi nhãn top 1 vượt 85% thành một thẻ. Mỗi lượt ký hiệu chỉ thêm một thẻ; đưa tay ra khỏi khung hoặc bấm **Thử từ tiếp theo** trước khi thêm lượt mới. Có thể xóa từng thẻ hoặc **Xóa cả câu**. Tắt công tắc giữ câu hiện có và ngừng thêm từ. Video upload không tự thêm vào câu.

Một số file `.mp4` của ViSign dùng codec `mp4v` mà trình duyệt không giải mã được. Web sẽ tự tải FFmpeg WebAssembly (~32 MB) khi gặp file như vậy, chuyển sang H.264 ngay trên thiết bị, rồi tiếp tục nhận diện. Điện thoại có thể mất thêm thời gian hoặc không đủ bộ nhớ cho video lớn; giới hạn tự chuyển là 128 MB.

Sau khi train model mới trong thư mục Lab bên cạnh, chạy `python sync_tflite_web.py` từ `Lab/CTR-GCN` để cập nhật `public/models/`, rồi commit các file model mới vào repo web.

Để tạo lại mẫu hướng dẫn từ các clip train hiện có, chạy `python export_pose8_guides.py` và `python export_visign_guides.py` trong `Lab/CTR-GCN`. Script kiểm tra manifest, nhãn và SHA-256 của model trước khi ghi `public/guides/`.
