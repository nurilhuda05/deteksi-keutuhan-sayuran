"""Modul inferensi end-to-end untuk deteksi keutuhan sayuran pada citra baru."""

import base64
import os
import sys
import cv2
import joblib
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.base import BaseEstimator, ClassifierMixin

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SVM_DIR = os.path.join(BASE_DIR, "classification", "output", "svm")
FKNN_DIR = os.path.join(BASE_DIR, "classification", "output", "fknn")

FITUR_UTAMA_COLS = (
    [f"hsi_{k}_{s}" for k in ("h", "s", "i") for s in ("mean", "std")]
    + [f"lbp_{i}" for i in range(10)]
    + ["area"]
)

FITUR_PEMBANDING_COLS = (
    [f"glcm_{p}" for p in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "asm")]
    + [f"lab_{k}_{s}" for k in ("l", "a", "b") for s in ("mean", "std")]
)

MODEL_REGISTRY = {
    "svm_utama_linear": {
        "model": "SVM Linear",
        "set_fitur": "HSI + LBP + Area",
        "grup": "Utama",
        "fitur": "utama",
        "path": os.path.join(SVM_DIR, "model_svm_utama_linear.joblib"),
    },
    "svm_utama_rbf": {
        "model": "SVM RBF",
        "set_fitur": "HSI + LBP + Area",
        "grup": "Utama",
        "fitur": "utama",
        "path": os.path.join(SVM_DIR, "model_svm_utama_rbf.joblib"),
    },
    "fknn_utama": {
        "model": "F-KNN (K=5, M=7)",
        "set_fitur": "HSI + LBP + Area",
        "grup": "Utama",
        "fitur": "utama",
        "path": os.path.join(FKNN_DIR, "model_fknn_utama.joblib"),
    },
    "svm_pembanding_linear": {
        "model": "SVM Linear",
        "set_fitur": "GLCM + Lab*",
        "grup": "Pembanding",
        "fitur": "pembanding",
        "path": os.path.join(SVM_DIR, "model_svm_pembanding_linear.joblib"),
    },
    "svm_pembanding_rbf": {
        "model": "SVM RBF",
        "set_fitur": "GLCM + Lab*",
        "grup": "Pembanding",
        "fitur": "pembanding",
        "path": os.path.join(SVM_DIR, "model_svm_pembanding_rbf.joblib"),
    },
    "fknn_pembanding": {
        "model": "F-KNN (K=5, M=3)",
        "set_fitur": "GLCM + Lab*",
        "grup": "Pembanding",
        "fitur": "pembanding",
        "path": os.path.join(FKNN_DIR, "model_fknn_pembanding.joblib"),
    },
}


class FuzzyKNN(BaseEstimator, ClassifierMixin):
    """Fuzzy K-Nearest Neighbor (Keller et al., 1985) sesuai klasifikasi_fknn.ipynb."""

    def __init__(self, k=3, m=3):
        self.k = k
        self.m = m

    def _bobot(self, jarak):
        jarak = np.maximum(jarak, 1e-12)
        return 1.0 / jarak ** (2.0 / (self.m - 1))

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.X_ = X
        onehot = (y[:, None] == self.classes_[None, :]).astype(float)
        d = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
        np.fill_diagonal(d, np.inf)
        nn = np.argsort(d, axis=1)[:, : self.k]
        frac = onehot[nn].mean(axis=1)
        self.U_ = 0.49 * frac + 0.51 * onehot
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        d = np.linalg.norm(X[:, None, :] - self.X_[None, :, :], axis=2)
        nn = np.argsort(d, axis=1)[:, : self.k]
        w = self._bobot(np.take_along_axis(d, nn, axis=1))
        return (self.U_[nn] * w[:, :, None]).sum(axis=1) / w.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def _register_fknn_for_pickle():
    """Pastikan FuzzyKNN dapat di-unpickle meski model disimpan dari __main__ notebook."""
    main_mod = sys.modules.get("__main__")
    if main_mod is not None and not hasattr(main_mod, "FuzzyKNN"):
        setattr(main_mod, "FuzzyKNN", FuzzyKNN)


def load_models():
    """Memuat seluruh model .joblib terlatih ke memori sekali saat aplikasi dimulai."""
    _register_fknn_for_pickle()
    loaded = {}
    for key, info in MODEL_REGISTRY.items():
        if os.path.exists(info["path"]):
            loaded[key] = joblib.load(info["path"])
    return loaded


def konversi_rgb_ke_hsi(img_bgr):
    """Konversi citra BGR ke ruang warna HSI (ternormalisasi 0.0 - 1.0)."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    R = img_rgb[:, :, 0]
    G = img_rgb[:, :, 1]
    B = img_rgb[:, :, 2]

    eps = 1e-8
    jumlah = R + G + B
    I = jumlah / 3.0

    nilai_min = np.minimum(np.minimum(R, G), B)
    S = np.where(jumlah > eps, 1.0 - (3.0 * nilai_min) / (jumlah + eps), 0.0)
    S = np.clip(S, 0.0, 1.0)

    pembilang = 0.5 * ((R - G) + (R - B))
    penyebut = np.sqrt((R - G) ** 2 + (R - B) * (G - B))
    cos_theta = np.where(penyebut > eps, pembilang / (penyebut + eps), 1.0)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta = np.arccos(cos_theta)

    H = np.where(B <= G, theta, 2.0 * np.pi - theta)
    H = np.where(penyebut > eps, H / (2.0 * np.pi), 0.0)
    H = np.clip(H, 0.0, 1.0)

    return np.stack([H, S, I], axis=-1)


def praproses_citra(img_bgr):
    """Menjalankan pipeline praproses 350x350 -> Median 3x3 -> Otsu S -> Dilasi 9x9 -> Fill Holes -> Erosi 9x9 -> Crop."""
    img_resize = cv2.resize(img_bgr, (350, 350))
    img_median = cv2.medianBlur(img_resize, 3)

    img_gray = cv2.cvtColor(img_median, cv2.COLOR_BGR2GRAY)
    img_hsv = cv2.cvtColor(img_median, cv2.COLOR_BGR2HSV)
    img_hsi = konversi_rgb_ke_hsi(img_median)

    kanal_s = img_hsv[:, :, 1]
    thresh_otsu, mask_otsu = cv2.threshold(kanal_s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = np.ones((9, 9), np.uint8)
    mask_dilasi = cv2.dilate(mask_otsu, kernel, iterations=1)

    mask_filled = mask_dilasi.copy()
    contours, _ = cv2.findContours(mask_filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(mask_filled, contours, -1, 255, thickness=cv2.FILLED)

    mask_final = cv2.erode(mask_filled, kernel, iterations=1)

    if np.count_nonzero(mask_final > 0) == 0:
        raise ValueError(
            "Objek sayur tidak terdeteksi pada citra. Pastikan sayur difoto di atas latar putih/netral polos."
        )

    masked_rgb = cv2.bitwise_and(img_median, img_median, mask=mask_final)
    masked_gray = cv2.bitwise_and(img_gray, img_gray, mask=mask_final)
    masked_hsi = img_hsi * (mask_final[:, :, np.newaxis] > 0)

    x, y, w, h = cv2.boundingRect(mask_final)
    return {
        "img_resize": img_resize,
        "kanal_s": kanal_s,
        "thresh_otsu": float(thresh_otsu),
        "mask_otsu": mask_otsu,
        "mask_final": mask_final,
        "rgb_crop": masked_rgb[y : y + h, x : x + w],
        "gray_crop": masked_gray[y : y + h, x : x + w],
        "hsi_crop": masked_hsi[y : y + h, x : x + w],
        "mask_crop": mask_final[y : y + h, x : x + w],
    }


def ekstrak_semua_fitur(hasil_prep):
    """Mengekstrak 17 Fitur Utama (HSI, LBP, Area) dan 12 Fitur Pembanding (GLCM, Lab*)."""
    rgb = hasil_prep["rgb_crop"]
    gray = hasil_prep["gray_crop"]
    hsi = hasil_prep["hsi_crop"]
    mask = hasil_prep["mask_crop"]

    # Fitur Utama: HSI (6)
    objek_hsi = hsi[mask > 0]
    fitur_utama = {}
    for idx, kanal in enumerate(["h", "s", "i"]):
        nilai = objek_hsi[:, idx]
        fitur_utama[f"hsi_{kanal}_mean"] = float(np.mean(nilai))
        fitur_utama[f"hsi_{kanal}_std"] = float(np.std(nilai))

    # Fitur Utama: LBP P=8, R=1 uniform (10)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_objek = lbp[mask > 0]
    hist, _ = np.histogram(lbp_objek, bins=10, range=(0, 10), density=False)
    hist = hist.astype(np.float64) / (hist.sum() + 1e-8)
    for i in range(10):
        fitur_utama[f"lbp_{i}"] = float(hist[i])

    # Fitur Utama: Area (1)
    fitur_utama["area"] = int(np.count_nonzero(mask > 0))

    # Fitur Pembanding: GLCM 4 arah (6)
    sudut = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    glcm = graycomatrix(gray, distances=[1], angles=sudut, levels=256, symmetric=True, normed=True)
    fitur_pembanding = {}
    for prop in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]:
        nilai = graycoprops(glcm, prop)[0]
        fitur_pembanding[f"glcm_{prop.lower()}"] = float(np.mean(nilai))

    # Fitur Pembanding: CIE L*a*b* (6)
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    objek_lab = lab[mask > 0]
    for idx, kanal in enumerate(["l", "a", "b"]):
        nilai = objek_lab[:, idx]
        fitur_pembanding[f"lab_{kanal}_mean"] = float(np.mean(nilai))
        fitur_pembanding[f"lab_{kanal}_std"] = float(np.std(nilai))

    return fitur_utama, fitur_pembanding


def _encode_png_b64(img):
    """Mengonversi array citra BGR atau grayscale menjadi base64 PNG data URI."""
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _prediksi_satu_model(model, X_row):
    """Menghasilkan label prediksi dan skor keyakinan dari model Pipeline."""
    pred = int(model.predict(X_row)[0])
    label = "Utuh" if pred == 1 else "Tidak Utuh"

    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(X_row)[0]
        skor_utuh = float(prob[1])
        info_skor = f"Keanggotaan Utuh: {skor_utuh * 100:.1f}% | Tidak Utuh: {(1 - skor_utuh) * 100:.1f}%"
    elif hasattr(model, "decision_function"):
        margin = float(model.decision_function(X_row)[0])
        info_skor = f"Decision Score SVM: {margin:+.4f}"
    else:
        info_skor = "-"

    return pred, label, info_skor


def prediksi_citra(img_bgr, models):
    """Menjalankan praproses, ekstraksi fitur, dan prediksi pada seluruh model terlatih."""
    hasil_prep = praproses_citra(img_bgr)
    fitur_utama, fitur_pembanding = ekstrak_semua_fitur(hasil_prep)

    X_utama = np.array([[fitur_utama[c] for c in FITUR_UTAMA_COLS]], dtype=np.float64)
    X_pembanding = np.array([[fitur_pembanding[c] for c in FITUR_PEMBANDING_COLS]], dtype=np.float64)

    semua_prediksi = []

    for key, info in MODEL_REGISTRY.items():
        if key not in models:
            continue
        X_in = X_utama if info["fitur"] == "utama" else X_pembanding
        pred, label, info_skor = _prediksi_satu_model(models[key], X_in)
        semua_prediksi.append({
            "key": key,
            "model": info["model"],
            "set_fitur": info["set_fitur"],
            "grup": info["grup"],
            "pred": pred,
            "label": label,
            "info_skor": info_skor,
        })

    jumlah_utuh = sum(1 for item in semua_prediksi if item["pred"] == 1)
    total_model = len(semua_prediksi)
    pred_mayoritas = 1 if jumlah_utuh >= (total_model / 2) else 0
    label_mayoritas = "Utuh" if pred_mayoritas == 1 else "Tidak Utuh"
    jumlah_setuju = jumlah_utuh if pred_mayoritas == 1 else (total_model - jumlah_utuh)

    visual = {
        "asli": _encode_png_b64(hasil_prep["img_resize"]),
        "otsu": _encode_png_b64(hasil_prep["mask_otsu"]),
        "mask": _encode_png_b64(hasil_prep["mask_final"]),
        "rgb_crop": _encode_png_b64(hasil_prep["rgb_crop"]),
        "gray_crop": _encode_png_b64(hasil_prep["gray_crop"]),
    }

    return {
        "ringkasan": {
            "pred": pred_mayoritas,
            "label": label_mayoritas,
            "jumlah_setuju": jumlah_setuju,
            "total_model": total_model,
        },
        "semua_prediksi": semua_prediksi,
        "visual": visual,
        "thresh_otsu": hasil_prep["thresh_otsu"],
        "ukuran_crop": f"{hasil_prep['rgb_crop'].shape[1]} × {hasil_prep['rgb_crop'].shape[0]} px",
        "fitur_utama": fitur_utama,
        "fitur_pembanding": fitur_pembanding,
    }
