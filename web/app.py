from flask import Flask, render_template, request, redirect, url_for
import numpy as np
import tensorflow as tf
import cv2
import os
from werkzeug.utils import secure_filename

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

model = tf.keras.models.load_model("../models/cnn_brain_tumor.h5")

CLASS_NAMES = ["Glioma", "Meningioma", "No-tumor", "Pituitary"]

def preprocess(img_path):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224,224))
    img = img.astype("float32")/255.0
    return np.expand_dims(img, 0)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["image"]
    filename = secure_filename(file.filename)
    save_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(save_path)

    x = preprocess(save_path)
    pred = model.predict(x)[0]
    idx = int(np.argmax(pred))

    return render_template(
        "result.html",
        image_url=save_path,
        label=CLASS_NAMES[idx],
        confidence=f"{pred[idx]*100:.2f}%"
    )

if __name__ == "__main__":
    app.run(debug=True, port=5000)
