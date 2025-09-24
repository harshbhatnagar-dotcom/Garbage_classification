import numpy as np
from flask import Flask, request, render_template
import tensorflow as tf
from tensorflow.keras.models import load_model
import base64
from io import BytesIO

# Initialize Flask app
app = Flask(__name__)

# Load trained model
model = load_model("garbage_classification.h5")

# Class names (make sure order matches training)
class_names=["cardboard","glass","metal","paper","plastic","trash"]

# Image preprocessing (same as training pipeline)
def load_and_prep_image_bytes(image_bytes, img_shape=224):
    img = tf.io.decode_image(image_bytes, channels=3)   # decode bytes
    img = tf.image.resize(img, [img_shape, img_shape])
    
    return img

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["file"]
        if file:
            # Read file as bytes (no saving)
            img_bytes = file.read()
            img_tensor = load_and_prep_image_bytes(img_bytes)

            # Predict
            pred = model.predict(tf.expand_dims(img_tensor, axis=0))

            # Get predicted class
            if len(pred[0]) > 1:
                pred_class = class_names[np.argmax(pred)]
            else:
                pred_class = class_names[int(tf.round(pred)[0][0])]

            img_data = base64.b64encode(img_bytes).decode("utf-8")
            img_data = f"data:image/jpeg;base64,{img_data}"

            return render_template("index.html", prediction=pred_class, img_data=img_data)

    return render_template("index.html", prediction=None)

if __name__ == "__main__":
    app.run(debug=True)
