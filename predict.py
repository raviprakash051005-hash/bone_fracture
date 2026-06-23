import argparse
import os
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, 'models', 'bone_fracture_detection_model.h5')

def predict_fracture(img_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f'Model file not found at {model_path}. Run train.py first.')
    if not os.path.exists(img_path):
        raise FileNotFoundError(f'Image file not found: {img_path}')

    model = load_model(model_path)
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0

    prediction = model.predict(img_array)
    return float(prediction[0][0])


def main():
    parser = argparse.ArgumentParser(description='Predict bone fracture from an image.')
    parser.add_argument(
        'image_path',
        nargs='?',
        default=os.path.join(BASE_DIR, 'test_image.jpg'),
        help='Path to the image file to predict.'
    )
    args = parser.parse_args()

    score = predict_fracture(args.image_path)
    if score > 0.5:
        print('Fracture Detected')
    else:
        print('No Fracture Detected')
    print(f'Prediction score: {score:.4f}')


if __name__ == '__main__':
    main()
