"""
瑜伽辨識 API 伺服器
提供靜態檔案 + Claude AI 深度分析 API。

用法:
    python web/api_server.py
    # 開啟 http://localhost:8888
"""

import http.server
import json
import os
import subprocess
from urllib.parse import urlparse

PORT = 8888
DIRECTORY = os.path.dirname(os.path.abspath(__file__))

MIME_OVERRIDES = {
    ".wasm": "application/wasm",
    ".onnx": "application/octet-stream",
    ".task": "application/octet-stream",
    ".mjs": "text/javascript",
}

SYSTEM_PROMPT = """你是一位專業的瑜伽教練。根據學員的姿勢分析數據，提供具體、鼓勵性的中文指導建議。

回應格式：
1. 先肯定做得好的部分（1-2句）
2. 列出 2-3 個最重要的修正重點，每個包含：具體動作指示 + 為什麼重要
3. 最後給一句鼓勵的話

保持簡潔，總共不超過 200 字。"""


def call_claude(pose_data: dict) -> str:
    """用 claude -p 呼叫 Claude 分析姿勢。"""
    pose_class = pose_data.get("pose_class", "unknown")
    score = pose_data.get("score", {})
    total = score.get("total", 0)
    joints = score.get("joints", {})
    advice = pose_data.get("advice", [])

    # 組裝提示
    joint_details = []
    for name, info in joints.items():
        status = "✓" if info["diff"] < 15 else "✗"
        joint_details.append(f"  {status} {name}: {info['angle']}° (理想 {info['ideal']}°, 偏差 {info['diff']}°)")

    prompt = f"""學員正在做「{pose_class}」，整體評分 {total}/100。

關節分析：
{chr(10).join(joint_details)}

請根據以上數據給出指導建議。"""

    try:
        result = subprocess.run(
            ["claude", "-p", "--model", "sonnet"],
            input=f"{SYSTEM_PROMPT}\n\n{prompt}",
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
        return f"分析失敗: {result.stderr[:200]}"
    except FileNotFoundError:
        return "找不到 claude CLI，請確認已安裝 Claude Code"
    except subprocess.TimeoutExpired:
        return "分析超時，請稍後再試"


class APIHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def guess_type(self, path):
        ext = os.path.splitext(path)[1].lower()
        return MIME_OVERRIDES.get(ext, super().guess_type(path))

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/analyze":
            content_len = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_len)
            try:
                pose_data = json.loads(body)
                result = call_claude(pose_data)
                response = json.dumps({"analysis": result}, ensure_ascii=False)
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(response.encode("utf-8"))
            except Exception as e:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode())
        else:
            self.send_response(404)
            self.end_headers()


if __name__ == "__main__":
    with http.server.HTTPServer(("", PORT), APIHandler) as httpd:
        print(f"瑜伽辨識應用: http://localhost:{PORT}")
        print("含 Claude AI 深度分析 API")
        print("按 Ctrl+C 停止")
        httpd.serve_forever()
