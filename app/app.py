"""Server web Flask lokal untuk demo prediksi keutuhan sayuran pada citra baru."""

import os
import cv2
import numpy as np
from flask import Flask, render_template, request

from predictor import load_models, prediksi_citra

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # Maks 16 MB

MODELS = load_models()


def baca_citra_dari_request(req):
    """Membaca citra BGR dari file yang diunggah."""
    file_upload = req.files.get("gambar")

    if file_upload and file_upload.filename:
        data_bytes = file_upload.read()
        arr = np.frombuffer(data_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError("File yang diunggah tidak dapat dibaca sebagai gambar yang valid.")
        return img_bgr, file_upload.filename

    raise ValueError("Silakan pilih atau unggah gambar sayur terlebih dahulu.")


@app.route("/", methods=["GET", "POST"])
def index():
    hasil = None
    error_msg = None
    nama_sumber = None

    if request.method == "POST":
        try:
            img_bgr, nama_sumber = baca_citra_dari_request(request)
            hasil = prediksi_citra(img_bgr, MODELS)
        except Exception as exc:
            error_msg = str(exc)

    return render_template(
        "index.html",
        hasil=hasil,
        nama_sumber=nama_sumber,
        error_msg=error_msg,
    )


if __name__ == "__main__":
    print("Model dimuat:", list(MODELS.keys()))
    print("Buka di browser: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
