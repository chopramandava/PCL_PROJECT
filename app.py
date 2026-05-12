from flask import Flask, render_template, request
import numpy as np
import cv2
from tensorflow.keras.models import load_model

app = Flask(__name__)

model = load_model("model/eye_model.h5")

# USE YOUR CLASS ORDER HERE
classes = ["Astigmatism", "Cataract", "Glaucoma", "Normal"]

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['image']

    if file:
        file_bytes = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        img = cv2.resize(img, (224,224)) / 255.0
        img = np.expand_dims(img, axis=0)

        pred = model.predict(img)
        result = classes[np.argmax(pred)]
        confidence = np.max(pred) * 100

        return render_template("index.html", prediction=result, confidence=confidence)

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)