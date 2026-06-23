import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from model import build_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
train_dir = os.path.join(BASE_DIR, 'sample_data', 'train')
valid_dir = os.path.join(BASE_DIR, 'sample_data', 'valid')
model_dir = os.path.join(BASE_DIR, 'models')
os.makedirs(model_dir, exist_ok=True)
model_path = os.path.join(model_dir, 'bone_fracture_detection_model.h5')

img_height, img_width = 224, 224

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)
valid_datagen = ImageDataGenerator(rescale=1.0 / 255)


def main():
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(img_height, img_width),
        batch_size=32,
        class_mode='binary',
        shuffle=True
    )

    valid_generator = valid_datagen.flow_from_directory(
        valid_dir,
        target_size=(img_height, img_width),
        batch_size=32,
        class_mode='binary'
    )

    model = build_model(img_height, img_width)
    model.fit(train_generator, epochs=10, validation_data=valid_generator)
    model.save(model_path)
    print(f'Model saved to {model_path}')


if __name__ == '__main__':
    main()
