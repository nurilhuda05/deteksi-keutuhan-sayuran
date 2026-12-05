"""Server web Flask lokal untuk demo prediksi keutuhan sayuran pada citra baru."""

import csv
import os
import cv2
import numpy as np
from flask import Flask, abort, render_template, request, send_from_directory

from predictor import BASE_DIR, load_models, prediksi_citra

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # Maks 16 MB

MODELS = load_models()
CLASSIFICATION_OUT_DIR = os.path.join(BASE_DIR, "classification", "output")


def _baca_csv(path):
    """Membaca file CSV menjadi list dict."""
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def muat_ringkasan_evaluasi():
    """Memuat ringkasan hasil training, 5-fold CV, dan testing dari output klasifikasi."""
    split_rows = _baca_csv(os.path.join(CLASSIFICATION_OUT_DIR, "normalized", "split_dataset.csv"))
    total_data = len(split_rows)
    total_train = sum(1 for r in split_rows if r.get("split") == "train")
    total_test = sum(1 for r in split_rows if r.get("split") == "test")
    jenis_sayur = sorted({r.get("sayur", "") for r in split_rows if r.get("sayur")})

    evaluasi_models = []
    for row in _baca_csv(os.path.join(CLASSIFICATION_OUT_DIR, "svm", "hasil_evaluasi_svm.csv")):
        set_fitur = row["set_fitur"]
        fitur_ringkas = "HSI + LBP + Area" if "HSI" in set_fitur else "GLCM + Lab*"
        kategori = "Utama" if "Utama" in set_fitur else "Pembanding"
        evaluasi_models.append({
            "model": f"SVM {row['kernel'].upper()}",
            "fitur": fitur_ringkas,
            "kategori": kategori,
            "best_params": row["best_params"],
            "train_acc": f"{float(row['train_accuracy']) * 100:.2f}%",
            "cv_acc": f"{float(row['cv_accuracy_mean']) * 100:.2f}% ± {float(row['cv_accuracy_std']) * 100:.2f}%",
            "test_acc": f"{float(row['test_accuracy']) * 100:.2f}%",
            "test_prec": f"{float(row['test_precision']) * 100:.2f}%",
            "test_rec": f"{float(row['test_recall']) * 100:.2f}%",
            "test_f1": f"{float(row['test_f1']) * 100:.2f}%",
            "cm": f"TP={row['tp']}, TN={row['tn']}, FP={row['fp']}, FN={row['fn']}",
            "test_acc_num": float(row["test_accuracy"]),
        })

    for row in _baca_csv(os.path.join(CLASSIFICATION_OUT_DIR, "fknn", "hasil_evaluasi_fknn.csv")):
        set_fitur = row["set_fitur"]
        fitur_ringkas = "HSI + LBP + Area" if "HSI" in set_fitur else "GLCM + Lab*"
        kategori = "Utama" if "Utama" in set_fitur else "Pembanding"
        evaluasi_models.append({
            "model": "F-KNN",
            "fitur": fitur_ringkas,
            "kategori": kategori,
            "best_params": row["best_params"],
            "train_acc": f"{float(row['train_accuracy']) * 100:.2f}%",
            "cv_acc": f"{float(row['cv_accuracy_mean']) * 100:.2f}% ± {float(row['cv_accuracy_std']) * 100:.2f}%",
            "test_acc": f"{float(row['test_accuracy']) * 100:.2f}%",
            "test_prec": f"{float(row['test_precision']) * 100:.2f}%",
            "test_rec": f"{float(row['test_recall']) * 100:.2f}%",
            "test_f1": f"{float(row['test_f1']) * 100:.2f}%",
            "cm": f"TP={row['tp']}, TN={row['tn']}, FP={row['fp']}, FN={row['fn']}",
            "test_acc_num": float(row["test_accuracy"]),
        })

    per_sayur_map = {}
    meta_model_svm = {
        "utama_linear": ("SVM Linear", "Utama (HSI + LBP + Area)"),
        "utama_rbf": ("SVM RBF", "Utama (HSI + LBP + Area)"),
        "pembanding_linear": ("SVM Linear", "Pembanding (GLCM + Lab*)"),
        "pembanding_rbf": ("SVM RBF", "Pembanding (GLCM + Lab*)"),
    }
    for row in _baca_csv(os.path.join(CLASSIFICATION_OUT_DIR, "svm", "hasil_per_sayur_svm.csv")):
        key = meta_model_svm.get(row["model"], (row["model"], "-"))
        per_sayur_map.setdefault(key, {})[row["sayur"]] = f"{float(row['accuracy']) * 100:.2f}% ({row['benar']}/{row['jumlah_uji']})"

    meta_model_fknn = {
        "utama": ("F-KNN", "Utama (HSI + LBP + Area)"),
        "pembanding": ("F-KNN", "Pembanding (GLCM + Lab*)"),
    }
    for row in _baca_csv(os.path.join(CLASSIFICATION_OUT_DIR, "fknn", "hasil_per_sayur_fknn.csv")):
        key = meta_model_fknn.get(row["model"], (row["model"], "-"))
        per_sayur_map.setdefault(key, {})[row["sayur"]] = f"{float(row['accuracy']) * 100:.2f}% ({row['benar']}/{row['jumlah_uji']})"

    evaluasi_models.sort(key=lambda x: 0 if x["kategori"] == "Utama" else 1)

    per_sayur_rows = [{"model": m, "fitur": f, "scores": s} for (m, f), s in per_sayur_map.items()]
    per_sayur_rows.sort(key=lambda r: 0 if "Utama" in r["fitur"] else 1)

    model_terbaik = max(evaluasi_models, key=lambda x: x["test_acc_num"]) if evaluasi_models else None

    kandidat_grafik = [
        ("fknn", "perbandingan_fknn_vs_svm.png", "Perbandingan Akurasi Uji: F-KNN vs SVM (32 Data Uji)"),
        ("svm", "confusion_matrix_svm_utama.png", "Confusion Matrix — SVM Fitur Utama"),
        ("svm", "confusion_matrix_svm_pembanding.png", "Confusion Matrix — SVM Fitur Pembanding"),
        ("fknn", "confusion_matrix_fknn.png", "Tuning K×M & Confusion Matrix — F-KNN"),
    ]
    grafik_tersedia = [
        {"grup": g, "filename": fn, "judul": j}
        for g, fn, j in kandidat_grafik
        if os.path.isfile(os.path.join(CLASSIFICATION_OUT_DIR, g, fn))
    ]

    return {
        "total_data": total_data,
        "total_train": total_train,
        "total_test": total_test,
        "jenis_sayur": jenis_sayur,
        "model_terbaik": model_terbaik,
        "evaluasi_models": evaluasi_models,
        "per_sayur_rows": per_sayur_rows,
        "grafik_tersedia": grafik_tersedia,
    }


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
        active_menu="prediksi",
        hasil=hasil,
        nama_sumber=nama_sumber,
        error_msg=error_msg,
    )


@app.route("/evaluasi", methods=["GET"])
def evaluasi():
    ringkasan = muat_ringkasan_evaluasi()
    return render_template(
        "evaluasi.html",
        active_menu="evaluasi",
        ringkasan=ringkasan,
    )


@app.route("/eval-plot/<grup>/<path:filename>")
def eval_plot(grup, filename):
    if grup not in {"svm", "fknn", "normalized"}:
        abort(404)
    folder = os.path.join(CLASSIFICATION_OUT_DIR, grup)
    return send_from_directory(folder, filename)


if __name__ == "__main__":
    print("Model dimuat:", list(MODELS.keys()))
    print("Buka di browser: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
