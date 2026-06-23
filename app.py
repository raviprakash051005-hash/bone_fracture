import os
from flask import Flask, request, jsonify, render_template_string
from werkzeug.utils import secure_filename
from predict import predict_fracture

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp'}

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

HTML_FORM = '''
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8">
    <title>Bone Fracture Prediction</title>
  </head>
  <body>
    <h1>Bone Fracture Prediction</h1>
    <form method="post" action="/predict" enctype="multipart/form-data">
      <div>
        <label for="image">Upload an image:</label>
        <input type="file" name="image" accept="image/*" />
      </div>
      <div>
        <label for="image_path">Or use a local path:</label>
        <input type="text" name="image_path" placeholder="sample_data/valid/normal/example.jpg" size="50" />
      </div>
      <button type="submit">Predict</button>
    </form>
  </body>
</html>
'''


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    return render_template_string(HTML_FORM)


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    image_path = None

    if request.method == 'POST':
        uploaded_file = request.files.get('image')
        if uploaded_file and uploaded_file.filename:
            if not allowed_file(uploaded_file.filename):
                return jsonify({'error': 'Unsupported file type.'}), 400

            filename = secure_filename(uploaded_file.filename)
            image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            uploaded_file.save(image_path)
        else:
            image_path = request.form.get('image_path', '').strip()
    else:
        image_path = request.args.get('image_path', '').strip()

    if not image_path:
        return jsonify({'error': 'Provide an image upload or image_path parameter.'}), 400

    if not os.path.isabs(image_path):
        image_path = os.path.join(BASE_DIR, image_path)

    if not os.path.exists(image_path):
        return jsonify({'error': f'Image not found: {image_path}'}), 404

    try:
        score = predict_fracture(image_path)
    except Exception as exc:
        return jsonify({'error': str(exc)}), 500

    response = {
        'image_path': image_path,
        'score': score,
        'prediction': 'fracture' if score > 0.5 else 'no fracture'
    }
    return jsonify(response)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
