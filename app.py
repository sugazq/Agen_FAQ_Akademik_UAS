"""Web Agen FAQ Akademik. Jalankan: python app.py  lalu buka http://localhost:5000"""
from flask import Flask, jsonify, request, send_from_directory
from agent import AgenFAQ

app = Flask(__name__)
agen = AgenFAQ()          # model dimuat sekali saat server start


@app.after_request
def cors(resp):           # agar web/index.html (file statis) bisa memanggil API ini
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return resp


@app.get("/")
def index():
    return send_from_directory("web", "index.html")


@app.route("/api/tanya", methods=["POST", "OPTIONS"])
def tanya():
    data = request.get_json(silent=True) or {}
    return jsonify(agen.jawab(data.get("pertanyaan", "")))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
