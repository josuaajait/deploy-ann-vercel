"""
Cat vs Dog (ANN/CNN) - versi untuk Vercel.

Sama seperti app.py di repo modul, tetapi:
- model dijalankan dengan onnxruntime (model.onnx) agar tidak perlu TensorFlow;
- gambar diproses di memori, tidak disimpan ke folder (Vercel tidak mengizinkan
  menulis file di folder proyek).
"""
import base64
import io

import numpy as np
import onnxruntime as ort
from flask import Flask, render_template, request
from PIL import Image, UnidentifiedImageError

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024  # batas upload Vercel ~4,5 MB

session = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
INPUT_NAME = session.get_inputs()[0].name

class_dict = {0: "Cat (Kucing)", 1: "Dog (Anjing)"}


def predict_label(img):
    """Preprocessing sama dengan load_img(target_size=(256, 256)) / 255.0 di modul."""
    img = img.convert("RGB").resize((256, 256), Image.NEAREST)
    x = np.asarray(img, dtype=np.float32)[None] / 255.0
    prob_dog = float(session.run(None, {INPUT_NAME: x})[0][0][0])
    label = class_dict[int(round(prob_dog))]
    confidence = prob_dog if prob_dog >= 0.5 else 1 - prob_dog
    return label, round(confidence * 100, 1)


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files.get("image")
        if not file or file.filename == "":
            return render_template("index.html", error="Pilih gambar terlebih dahulu.")
        data = file.read()
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except (UnidentifiedImageError, OSError):
            return render_template("index.html", error="File bukan gambar yang valid.")

        prediction, confidence = predict_label(img)
        mime = Image.MIME.get(img.format, "image/jpeg")
        image_data = f"data:{mime};base64,{base64.b64encode(data).decode()}"
        return render_template("index.html", image_data=image_data,
                               prediction=prediction, confidence=confidence)

    return render_template("index.html")


@app.errorhandler(413)
def too_large(_):
    return render_template("index.html", error="Ukuran gambar maksimal 4 MB."), 413


if __name__ == "__main__":
    app.run(debug=True)
