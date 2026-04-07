"""
簡易開發伺服器（支援 CORS 和正確的 MIME 類型）

用法:
    python web/server.py
    # 然後開啟 http://localhost:8888
"""

import http.server
import functools
import os

PORT = 8888
DIRECTORY = os.path.dirname(os.path.abspath(__file__))

MIME_OVERRIDES = {
    ".wasm": "application/wasm",
    ".onnx": "application/octet-stream",
    ".task": "application/octet-stream",
    ".mjs": "text/javascript",
}


class CORSHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()

    def guess_type(self, path):
        ext = os.path.splitext(path)[1].lower()
        if ext in MIME_OVERRIDES:
            return MIME_OVERRIDES[ext]
        return super().guess_type(path)


if __name__ == "__main__":
    with http.server.HTTPServer(("", PORT), CORSHandler) as httpd:
        print(f"瑜伽辨識應用: http://localhost:{PORT}")
        print("按 Ctrl+C 停止")
        httpd.serve_forever()
