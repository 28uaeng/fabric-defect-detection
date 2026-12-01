"""Visualization utilities for detection results."""
import matplotlib.pyplot as plt
import cv2


def plot_detections(image, boxes, scores, class_names, ax=None):
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    return ax
