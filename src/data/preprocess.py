"""Image preprocessing: denoising, augmentation."""
import cv2
import numpy as np

def add_noise(image, intensity=0.05):
    gauss = np.random.normal(0, intensity * 255, image.shape).astype(np.float32)
    noisy = np.clip(image.astype(np.float32) + gauss, 0, 255)
    return noisy.astype(np.uint8)

def rgb_channel_split(image):
    return cv2.split(image)

def rgb_channel_merge(channels):
    return cv2.merge(channels)
