
from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
import tkinter as tk

from PIL import Image, ImageTk, ImageOps
from io import BytesIO
from threading import Lock
from flask import Flask, request, jsonify, render_template
import tensorflow as tf
import numpy as np

from PIL import Image, ImageOps
from io import BytesIO
from threading import Lock
import base64


app = Flask(__name__)

model = tf.keras.models.load_model("./model/melanoma_model2.keras")
model.summary()


latest_result = None
result_lock = Lock()




def build_grad_model():
    inputs = tf.keras.Input(shape=(256, 256, 3))

    x = inputs
    conv_outputs = None

    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue

        x = layer(x)

        if layer.name == "conv2d_1":
            conv_outputs = x

    if conv_outputs is None:
        raise ValueError("Could not find conv2d_1")

    return tf.keras.Model(
        inputs=inputs,
        outputs=[conv_outputs, x]
    )


grad_model = build_grad_model()



def prepare_image(image_bytes):
    image = Image.open(BytesIO(image_bytes))
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB").resize((256, 256))

    image_array = tf.keras.utils.img_to_array(image)
    image_array = np.expand_dims(image_array, axis=0)
    image_array = image_array / 255.0

    return image, image_array




def generate_grad_cam(image_array):

    image_tensor = tf.convert_to_tensor(
        image_array,
        dtype=tf.float32
    )

    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(
            image_tensor,
            training=False
        )

        class_score = predictions[:, 0]

    gradients = tape.gradient(class_score, conv_outputs)

    if gradients is None:
        raise ValueError("Grad-CAM gradients could not be calculated")

    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + tf.keras.backend.epsilon()
    )

    return heatmap.numpy()




def create_gradcam_overlay(original_image, heatmap):

    heatmap = np.clip(heatmap, 0, 1)

    heatmap = np.power(heatmap, 0.65)

    heatmap = heatmap / (heatmap.max() + 1e-8)

    heatmap = np.uint8(255 * heatmap)

    heatmap_image = Image.fromarray(heatmap, mode="L")

    heatmap_image = heatmap_image.resize(
        original_image.size,
        Image.Resampling.BILINEAR
    )

    
    color_stops = [
        (0,   (0, 0, 100)),
        (64,  (0, 100, 255)),
        (128, (0, 255, 100)),
        (180, (255, 255, 0)),
        (220, (255, 120, 0)),
        (255, (255, 0, 0))
    ]

    colored_array = np.zeros(
        (heatmap_image.height, heatmap_image.width, 3),
        dtype=np.uint8
    )

    gray_array = np.array(heatmap_image)

    for channel in range(3):

        xp = [stop[0] for stop in color_stops]
        fp = [stop[1][channel] for stop in color_stops]

        colored_array[:, :, channel] = np.interp(
            gray_array,
            xp,
            fp
        ).astype(np.uint8)

    colored_heatmap = Image.fromarray(
        colored_array,
        mode="RGB"
    )

    return Image.blend(
        original_image.convert("RGB"),
        colored_heatmap,
        0.65
    )




@app.route('/')
def index():
    return render_template("index.html")




@app.route('/latest-image', methods=['GET'])
def get_latest_image():

    with result_lock:
        result = latest_result

    if result is None:
        return jsonify({
            'error': 'No images available yet'
        }), 404

    return jsonify(result)




@app.route('/cnn/return', methods=['POST'])
def return_verdict():

    global latest_result

    image_bytes = request.get_data()

    if not image_bytes:
        return jsonify({'error': 'No image received'}), 400

    try:

        print(f"Received image: {len(image_bytes)} bytes")

        original_image, image_array = prepare_image(image_bytes)

        prediction = float(
            model.predict(image_array, verbose=0)[0][0]
        )

        print(f"Malignant score: {prediction:.4f}")

        heatmap = generate_grad_cam(image_array)

        gradcam_image = create_gradcam_overlay(
            original_image,
            heatmap
        )

        original_buffer = BytesIO()
        original_image.save(original_buffer, format="PNG")

        gradcam_buffer = BytesIO()
        gradcam_image.save(gradcam_buffer, format="PNG")

        original_base64 = base64.b64encode(
            original_buffer.getvalue()
        ).decode("utf-8")

        gradcam_base64 = base64.b64encode(
            gradcam_buffer.getvalue()
        ).decode("utf-8")

        with result_lock:

            latest_result = {
                "original": original_base64,
                "gradcam": gradcam_base64,
                "prediction": prediction
            }

        print("Grad-CAM generated successfully!")

        return jsonify({
            "prediction": prediction,
            "gradcam": gradcam_base64
        })

    except Exception as error:

        print(f"Processing error: {error}")

        return jsonify({
            'error': str(error)
        }), 500




if __name__ == '__main__':

    app.run(
        host='0.0.0.0',
        port=5000,
        debug=False,
        use_reloader=False
    )
