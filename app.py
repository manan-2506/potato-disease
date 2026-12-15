import base64
import io
import os
import threading
import traceback

from flask import Flask, jsonify, render_template, request
import numpy as np
from PIL import Image, ImageOps

try:
    import tflite_runtime.interpreter as tflite
except ImportError:
    import tensorflow as tf
    tflite = tf.lite

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TFLITE_PATH = os.path.join(BASE_DIR, 'model.tflite')
KERAS_PATH = os.path.join(BASE_DIR, 'model.h5')

class_names = ['Not_a_leaf', 'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy']
IMAGE_SIZE = 255

_predict_lock = threading.Lock()
_interpreter = None
_input_index = None
_output_index = None
_keras_model = None

if os.path.exists(TFLITE_PATH):
    _interpreter = tflite.Interpreter(model_path=TFLITE_PATH, num_threads=1)
    _interpreter.allocate_tensors()
    _input_index = _interpreter.get_input_details()[0]['index']
    _output_index = _interpreter.get_output_details()[0]['index']
    # Warm up once at startup
    _interpreter.set_tensor(_input_index, np.zeros((1, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32))
    _interpreter.invoke()
else:
    import tensorflow as tf
    _keras_model = tf.keras.models.load_model(KERAS_PATH, compile=False)
    _keras_model(np.zeros((1, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32), training=False)


def allowed_file(filename):
    """Return True if filename has a supported image extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'png', 'jpg', 'jpeg', 'webp'}


def prepare_image(file_storage):
    """Decode uploaded image bytes into a 255x255 RGB array and a lightweight base64 preview."""
    raw_bytes = file_storage.read()
    with Image.open(io.BytesIO(raw_bytes)) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img).convert('RGB')

        preview = pil_img.copy()
        preview.thumbnail((600, 600))
        buf = io.BytesIO()
        preview.save(buf, format='JPEG', quality=85)
        preview_uri = 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')

        resized = ImageOps.fit(pil_img, (IMAGE_SIZE, IMAGE_SIZE), method=Image.Resampling.BILINEAR)
        img_array = np.asarray(resized, dtype=np.float32)

    return img_array, preview_uri


def predict(img_array):
    """Run thread-safe inference and return (predicted_class, confidence)."""
    batch = np.expand_dims(img_array, axis=0)
    with _predict_lock:
        if _interpreter is not None:
            _interpreter.set_tensor(_input_index, batch)
            _interpreter.invoke()
            predictions = _interpreter.get_tensor(_output_index).copy()
        else:
            predictions = _keras_model(batch, training=False).numpy()

    raw_label = class_names[int(np.argmax(predictions[0]))]
    confidence = round(100 * float(np.max(predictions[0])), 2)
    is_leaf = raw_label != 'Not_a_leaf'
    predicted_class = raw_label if is_leaf else 'Not a leaf'
    return predicted_class, confidence, is_leaf


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'}), 200


@app.route('/', methods=['GET', 'POST'])
def home():
    is_fetch = request.headers.get('X-Requested-With') == 'fetch'

    if request.method == 'POST':
        def error_response(msg, status=400):
            if is_fetch:
                return jsonify({'error': msg}), status
            return render_template('index.html', message=msg), status

        if 'file' not in request.files:
            return error_response('No file part in request')

        file = request.files['file']
        if not file or file.filename == '':
            return error_response('No selected file')

        if not allowed_file(file.filename):
            return error_response('Allowed image types are png, jpg, jpeg, webp')

        try:
            img_array, image_uri = prepare_image(file)
            predicted_class, confidence, is_leaf = predict(img_array)

            if is_fetch:
                return jsonify({
                    'image_path': image_uri,
                    'predicted_label': predicted_class,
                    'confidence': confidence,
                    'is_leaf': is_leaf,
                })

            return render_template(
                'index.html',
                image_path=image_uri,
                actual_label=predicted_class,
                predicted_label=predicted_class,
                confidence=confidence,
                is_leaf=is_leaf,
            )
        except Exception as exc:
            app.logger.error('Prediction failed: %s\n%s', exc, traceback.format_exc())
            return error_response(f'Could not process image: {exc}', status=500)

    return render_template('index.html', message='Upload an image')


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5001))
    print(f"Starting server on http://127.0.0.1:{port}")
    app.run(debug=os.environ.get('FLASK_DEBUG', 'false').lower() == 'true', host='0.0.0.0', port=port)
