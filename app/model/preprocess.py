import cv2
import numpy as np
import torch
import torchvision.transforms as transforms

def preprocess_image(file_bytes):
    npimg = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(npimg, cv2.IMREAD_GRAYSCALE)

    img = cv2.resize(img, (256, 256))

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    img = transform(img)
    img = img.unsqueeze(0)  # batch size = 1
    return img
