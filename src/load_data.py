import os
import cv2
import numpy as np

def load_images(path, size=(100, 100)):
    faces = []
    labels = []
    label_map = {}
    label_id = 0

    for person in os.listdir(path):
        person_path = os.path.join(path, person)

        # Skip if not folder
        if not os.path.isdir(person_path):
            continue

        label_map[label_id] = person

        for img_name in os.listdir(person_path):
            img_path = os.path.join(person_path, img_name)

            # Read image
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            if img is None:
                continue

            img = cv2.resize(img, size)
            faces.append(img.flatten())
            labels.append(label_id)

        label_id += 1

    return np.array(faces).T, np.array(labels), label_map