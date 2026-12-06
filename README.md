# VOYA Lab Web

Web tĩnh để thử 7 model TFLite bằng camera. MediaPipe trích xuất keypoint, LiteRT chạy suy luận trong trình duyệt; không cần backend và không gửi video lên server.

## Cấu trúc

- `index.html`, `app.js`, `app.css`, `preprocess.js`: giao diện và tiền xử lý.
- `public/models/`: `catalog.json` và 7 bộ `model.tflite`, `labels.json`, `model_info.json`.
- `public/vendor/`: MediaPipe Hands; `public/litert-wasm/`: LiteRT Wasm.
- `.github/workflows/deploy.yml`: build và triển khai GitHub Pages từ nhánh `main`.

`node_modules/` và `dist/` được bỏ qua bởi Git. Checkpoint, dataset và code huấn luyện không nằm trong repo web.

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
