from PIL import Image
import os

def create_dummy_images(folder, count):
    os.makedirs(folder, exist_ok=True)
    for i in range(count):
        img = Image.new('RGB', (224, 224), color=(255, 255, 255))  # white image
        img.save(os.path.join(folder, f'dummy_{i}.jpg'))

create_dummy_images('sample_data/train/normal', 5)
create_dummy_images('sample_data/train/fractured', 5)
create_dummy_images('sample_data/valid/normal', 2)
create_dummy_images('sample_data/valid/fractured', 2)
