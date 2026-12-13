"""Visualization utilities for detection results."""
import matplotlib.pyplot as plt
import cv2


def plot_detections(image, boxes, scores, class_names, ax=None):
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).copy()
    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = (int(value) for value in box)
        cv2.rectangle(image_rgb, (x1, y1), (x2, y2), (220, 38, 38), 2)
        label = f"{score:.2f}"
        cv2.putText(
            image_rgb,
            label,
            (x1, max(y1 - 4, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (220, 38, 38),
            1,
            cv2.LINE_AA,
        )
    ax.imshow(image_rgb)
    return ax
