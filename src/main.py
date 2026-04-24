import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from load_data import load_images
from pca import compute_pca, project_faces
from ann_model import train_ann
from utils import test_model

# Load dataset
X, y, label_map = load_images("../dataset/faces")

# Train-Test Split (60-40)
X_train, X_test, y_train, y_test = train_test_split(
    X.T, y, test_size=0.4, random_state=42, stratify=y
)

X_train = X_train.T
X_test = X_test.T

k_values = [5, 10, 20, 30, 40, 50]
accuracies = []

for k in k_values:
    print(f"\nRunning for k = {k}")

    mean_face, eigenfaces = compute_pca(X_train, k)

    X_train_proj = project_faces(X_train, mean_face, eigenfaces)
    X_test_proj = project_faces(X_test, mean_face, eigenfaces)

    model = train_ann(X_train_proj, y_train)

    acc = test_model(model, X_test_proj, y_test)
    accuracies.append(acc)

    print(f"Accuracy: {acc:.4f}")

# Save graph
os.makedirs("../results", exist_ok=True)

plt.plot(k_values, accuracies, marker='o')
plt.xlabel("k (Eigenfaces)")
plt.ylabel("Accuracy")
plt.title("Accuracy vs k")
plt.grid()

plt.savefig("../results/accuracy_vs_k.png")
plt.show()