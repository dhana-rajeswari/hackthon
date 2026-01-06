import os
import urllib.request
import tensorflow as tf
from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import cv2
import os
from PIL import Image

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

MODEL_URL = "https://github.com/dhana-rajeswari/hackthon/releases/download/v1.0/dfu_risk_model.keras"
MODEL_PATH = "dfu_risk_model.keras"

if not os.path.exists(MODEL_PATH):
    print("Downloading model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

model = tf.keras.models.load_model(MODEL_PATH)

labels = ["Low Risk", "Moderate Risk", "High Risk"]

def preprocess_image(img_path):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["image"]
        if file:
            path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(path)

            img = preprocess_image(path)
            prediction = model.predict(img)
            risk = labels[np.argmax(prediction)]

            return render_template(
                "result.html",
                risk=risk,
                image=file.filename
            )

    return render_template("index.html")

if __name__ == "__main__":
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    app.run(host="0.0.0.0", port=10000)


