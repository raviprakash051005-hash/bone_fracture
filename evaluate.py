import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
valid_dir = os.path.join(BASE_DIR, 'sample_data', 'valid')
model_path = os.path.join(BASE_DIR, 'models', 'bone_fracture_detection_model.h5')


def main():
    if not os.path.exists(model_path):
        raise FileNotFoundError(f'Model not found at {model_path}. Run train.py first.')

    model = load_model(model_path)
    valid_datagen = ImageDataGenerator(rescale=1.0 / 255)
    valid_generator = valid_datagen.flow_from_directory(
        valid_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode='binary'
    )

    test_loss, test_acc = model.evaluate(valid_generator)
    print(f'Test Accuracy: {test_acc:.4f}')


if __name__ == '__main__':
    main()
