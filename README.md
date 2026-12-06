# VOYA Lab Web

Web tĩnh để thử 7 model TFLite bằng camera. MediaPipe trích xuất keypoint, LiteRT chạy suy luận trong trình duyệt; không cần backend và không gửi video lên server.

## Cấu trúc

- `index.html`, `app.js`, `app.css`, `preprocess.js`: giao diện và tiền xử lý.
- `public/models/`: `catalog.json` và 7 bộ `model.tflite`, `labels.json`, `model_info.json`.
- `public/vendor/`: MediaPipe Hands; `public/litert-wasm/`: LiteRT Wasm.
- `.github/workflows/deploy.yml`: build và triển khai GitHub Pages từ nhánh `main`.

`node_modules/` và `dist/` được bỏ qua bởi Git. Checkpoint, dataset và code huấn luyện không nằm trong repo web.

## Kết quả ViSign trên tập test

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

Sau khi train model mới trong thư mục Lab bên cạnh, chạy `python sync_tflite_web.py` từ `Lab/CTR-GCN` để cập nhật `public/models/`, rồi commit các file model mới vào repo web.

## Đưa lên GitHub Pages

1. Tạo repo GitHub với **thư mục này làm gốc**, đưa code cùng `public/models/` lên nhánh `main`.
2. Trong repo, chọn **Settings → Pages → Build and deployment → Source: GitHub Actions**.
3. Push lên `main`; workflow cài dependencies, build `dist/` và triển khai. URL mặc định là `https://<user>.github.io/<repo>/`.

Vite tự chọn tiền tố `/<repo>/` trong GitHub Actions; với repo tên `<user>.github.io`, tiền tố là `/`. Nếu dùng domain riêng, đặt biến môi trường `VOYA_WEB_BASE=/` ở bước build của workflow. Không commit `dist/` hay `node_modules/`.

Các model trong `public/models/` sẽ được tải công khai khi repo và GitHub Pages được xuất bản. Gói MediaPipe Hands và LiteRT.js dùng giấy phép Apache-2.0; xem [THIRD_PARTY.md](THIRD_PARTY.md).
