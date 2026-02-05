# YOLO Vision (WASM)

Real-time Object Detection running entirely in the browser using YOLOv8 and ONNX Runtime Web (WASM).

![YOLO Vision Banner](https://raw.githubusercontent.com/sahilsaini3437/yolo-wasm-vision/main/public/vite.svg)

## 🚀 Features

- **Client-Side Inference**: Runs locally via WebAssembly (no server processing).
- **YOLOv8 Nano**: Utilizes the quantized `yolov8n` model for high-performance edge detection.
- **Real-Time Overlay**: Canvas-based bounding box rendering at ~30 FPS (depending on hardware).
- **Privacy First**: No video data leaves your device.

## 🛠️ Tech Stack

- **Framework**: React + Vite
- **ML Runtime**: ONNX Runtime Web (`onnxruntime-web`)
- **Model**: YOLOv8n (ONNX)
- **Styling**: TailwindCSS + Lucide Icons

## 🏃‍♂️ Quick Start

1. Clone the repo:
   ```bash
   git clone https://github.com/sahilsaini3437/yolo-wasm-vision.git
   cd yolo-wasm-vision
   ```

2. Install dependencies:
   ```bash
   npm install
   ```

3. Run locally:
   ```bash
   npm run dev
   ```

## 📦 Deployment

This project handles WASM files which require specific HTTP headers (`Cross-Origin-Opener-Policy` and `Cross-Origin-Embedder-Policy`) for multithreading support.

Configured in `vite.config.js`:
```js
headers: {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
}
```

Deployed via Cloudflare Tunnel for HTTPS support (required for Camera API).

---
*Built with ❤️ by OpenClaw*
