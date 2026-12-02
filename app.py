import base64
import io
import os
import traceback

from flask import Flask, render_template, request
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload

# Load the model (compile=False skips optimizer state to save RAM on Render)
model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model.h5')
model = tf.keras.models.load_model(model_path, compile=False)
class_names = ['Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy']
IMAGE_SIZE = 255

# Warm up inference graph at startup so the first user upload is fast and won't timeout
model(np.zeros((1, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32), training=False)


def allowed_file(filename):
    """Return True if filename has a supported image extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'png', 'jpg', 'jpeg', 'webp'}


def prepare_image(file_storage):
    """Decode uploaded image bytes into a 255x255 RGB array and a lightweight base64 preview."""
    raw_bytes = file_storage.read()
    with Image.open(io.BytesIO(raw_bytes)) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img).convert('RGB')

        # Build a small preview data URI so no files need to be written to disk
        preview = pil_img.copy()
        preview.thumbnail((600, 600))
        buf = io.BytesIO()
        preview.save(buf, format='JPEG', quality=85)
        preview_uri = 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')

        resized = pil_img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST)
        img_array = np.asarray(resized, dtype=np.float32)

    return img_array, preview_uri


def predict(img_array):
    """Run direct forward pass (lower memory and latency than model.predict)."""
    batch = np.expand_dims(img_array, axis=0)
    predictions = model(batch, training=False).numpy()

    predicted_class = class_names[int(np.argmax(predictions[0]))]
    confidence = round(100 * float(np.max(predictions[0])), 2)
    return predicted_class, confidence


@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        if 'file' not in request.files:
            return render_template('index.html', message='No file part in request')

        file = request.files['file']
        if not file or file.filename == '':
            return render_template('index.html', message='No selected file')

        if not allowed_file(file.filename):
            return render_template('index.html', message='Allowed image types are png, jpg, jpeg, webp')

        try:
            img_array, image_uri = prepare_image(file)
            predicted_class, confidence = predict(img_array)
            return render_template(
                'index.html',
                image_path=image_uri,
                actual_label=predicted_class,
                predicted_label=predicted_class,
                confidence=confidence,
            )
        except Exception as exc:
            app.logger.error('Prediction failed: %s\n%s', exc, traceback.format_exc())
            return render_template('index.html', message=f'Could not process image: {exc}')

    return render_template('index.html', message='Upload an image')


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5001))
    print(f"Starting server on http://127.0.0.1:{port}")
    app.run(debug=os.environ.get('FLASK_DEBUG', 'false').lower() == 'true', host='0.0.0.0', port=port)
