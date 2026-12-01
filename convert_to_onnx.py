"""
Konversi model Keras (model.h5 dari repo modul) ke format ONNX.

Alasan: TensorFlow (~600 MB) terlalu besar untuk Vercel, sedangkan
model ONNX cukup dijalankan dengan onnxruntime (~50 MB).
Model, bobot, dan arsitekturnya tetap sama; hanya formatnya yang berubah.

Jalankan (di env deploy-model-ann yang berisi TensorFlow 2.15 + tf2onnx):
    python convert_to_onnx.py
"""
import numpy as np
import onnxruntime as ort
import tensorflow as tf
import tf2onnx
from PIL import Image
from tensorflow.keras.models import load_model

SRC = "../dts-deployment-ann-main/model.h5"
DST = "model.onnx"

model = load_model(SRC)
spec = (tf.TensorSpec((None, 256, 256, 3), tf.float32, name="image"),)
tf2onnx.convert.from_keras(model, input_signature=spec, opset=13, output_path=DST)
print("Model disimpan ke", DST)

# Cek: hasil Keras dan ONNX harus sama
sess = ort.InferenceSession(DST, providers=["CPUExecutionProvider"])
for name in ["cat.jpeg", "dog.jpeg"]:
    img = Image.open(f"../dts-deployment-ann-main/static/uploads/{name}").convert("RGB")
    x = np.asarray(img.resize((256, 256), Image.NEAREST), dtype=np.float32)[None] / 255.0
    p_keras = float(model.predict(x, verbose=0)[0][0])
    p_onnx = float(sess.run(None, {"image": x})[0][0][0])
    print(f"{name:9s} keras={p_keras:.6f} onnx={p_onnx:.6f}")
