"""Image preprocessing: denoising, augmentation."""
import cv2
import numpy as np

def add_noise(image, intensity=0.05):
    gauss = np.random.normal(0, intensity*255, image.shape).astype(np.uint8)
    return cv2.add(image, gauss)

def rgb_channel_split(image):
    return cv2.split(image)

def rgb_channel_merge(channels):
    return cv2.merge(channels)
