import io
import sys
from pathlib import Path

from flask import Flask, request, jsonify, render_template_string
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from common import load_trained
from predict import predict_image

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit

# Load model once at startup
model, threshold = load_trained()

HTML = r"""
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>BridgeGuard AI</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
           background: #0a0a0a; color: #f5f5f5; display: flex; justify-content: center;
           align-items: center; min-height: 100vh; margin: 0; }
    .card { background: #141414; border: 1px solid #262626; border-radius: 16px;
            padding: 32px; width: 100%; max-width: 420px; text-align: center; }
    input[type=file] { margin: 20px 0; color: #aaa; }
    button { background: #00d4ff; color: #000; border: none; padding: 10px 24px;
             border-radius: 8px; font-weight: 600; cursor: pointer; }
    .result { margin-top: 24px; padding: 16px; border-radius: 12px; background: #1e1e1e; }
    .cracked { color: #ff4d4d; font-weight: 700; }
    .uncracked { color: #2ecc71; font-weight: 700; }
    * { box-sizing: border-box; }
    button:disabled { opacity: .5; cursor: wait; }
    #preview { max-width: 100%; max-height: 260px; margin: 16px auto 0; border-radius: 12px; }
    .note { color: #999; font-size: 13px; }
    ul { list-style: none; padding: 0; font-size: 13px; text-align: left; }
    li { padding: 6px 0; border-top: 1px solid #262626; overflow-wrap: anywhere; }
  </style>
</head>
<body>
  <div class="card">
    <h2>BridgeGuard AI</h2>
    <p style="color:#888; font-size:14px;">Upload a concrete surface image to detect cracks.</p>
    <form id="form">
      <input type="file" id="file" accept="image/*" required />
      <br />
      <img id="preview" alt="Selected concrete surface" hidden />
      <br />
      <button type="submit" id="analyze">Analyze Image</button>
    </form>
    <div id="output" aria-live="polite"></div>
    <p class="note">AI result only. An inspector must verify it, including "Uncracked".</p>
    <ul id="history"></ul>
    <button type="button" id="download" hidden>Download report</button>
  </div>
  <script>
    const $ = (id) => document.getElementById(id);
    const rows = [];

    $('file').onchange = () => {
      const file = $('file').files[0];
      URL.revokeObjectURL($('preview').src);
      $('output').textContent = '';
      $('preview').hidden = !file;
      if (file) $('preview').src = URL.createObjectURL(file);
    };

    $('form').onsubmit = async (e) => {
      e.preventDefault();
      const file = $('file').files[0];
      if (!file) return;
      const fd = new FormData();
      fd.append('image', file);
      $('analyze').disabled = $('file').disabled = true;
      $('analyze').textContent = 'Analyzing...';
      $('output').textContent = '';
      try {
        const res = await fetch('/api/predict', { method: 'POST', body: fd });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Request failed');
        const conf = data.confidence.toFixed(2) + '%';
        const box = document.createElement('div');
        box.className = 'result';
        const label = document.createElement('div');
        label.className = data.label === 'Cracked' ? 'cracked' : 'uncracked';
        label.style.fontSize = '20px';
        label.textContent = data.label;
        const score = document.createElement('div');
        score.textContent = 'Confidence: ' + conf;
        box.append(label, score);
        $('output').append(box);

        const row = `${new Date().toLocaleString()} | ${file.name} | ${data.label} | ${conf}`;
        rows.push(row);
        const li = document.createElement('li');
        li.textContent = row;
        $('history').prepend(li);
        $('download').hidden = false;
      } catch (err) {
        $('output').textContent = 'Analysis failed: ' + err.message;
      } finally {
        $('analyze').disabled = $('file').disabled = false;
        $('analyze').textContent = 'Analyze Image';
      }
    };

    $('download').onclick = () => {
      const text = ['BridgeGuard AI report (AI results, not verified by an inspector)', '', ...rows].join('\n');
      const a = document.createElement('a');
      a.href = URL.createObjectURL(new Blob([text], { type: 'text/plain' }));
      a.download = 'bridgeguard-report.txt';
      a.click();
      URL.revokeObjectURL(a.href);
    };
  </script>
</body>
</html>
"""

@app.route("/")
def index():
  return app.send_static_file("index.html")

@app.route("/api/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    try:
        image = Image.open(io.BytesIO(request.files["image"].read()))
        image = ImageOps.exif_transpose(image).convert("RGB")
    except Exception:
        return jsonify({"error": "Invalid or damaged image file"}), 400
    return jsonify(predict_image(image, model, threshold))

@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "Image is larger than 10 MB"}), 413

if __name__ == "__main__":
    app.run(debug=False, port=5000)