# preprocess.py
# This file loads images from the dataset and prepares them for the model

import os
from PIL import Image
from torchvision import transforms

# Define transformations: resize images and convert to tensor
transform = transforms.Compose([
    transforms.Resize((224, 224)),  # all images resized to 224x224
    transforms.ToTensor()           # convert to PyTorch tensor
])

def load_images_from_folder(folder_path):
    """
    Load images from the dataset folder and label them.
    Labels:
        0 = real
        1 = AI-generated
    Returns:
        images: list of tensors
        labels: list of ints
    """
    images = []
    labels = []

    # loop over two subfolders: 'real' and 'ai_generated'
    for label, subfolder in enumerate(['real', 'ai_generated']):
        path = os.path.join(folder_path, subfolder)
        for filename in os.listdir(path):
            if filename.endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(path, filename)
                img = Image.open(img_path).convert('RGB')  # ensure 3 channels
                img = transform(img)
                images.append(img)
                labels.append(label)
    return images, labels