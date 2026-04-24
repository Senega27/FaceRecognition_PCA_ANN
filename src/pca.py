import numpy as np 

def compute_pca(X, k):
    mean_face = np.mean(X, axis=1).reshape(-1, 1)
    A = X - mean_face

    C = np.dot(A.T, A)

    # FIX: use eigh instead of eig
    eigenvalues, eigenvectors = np.linalg.eigh(C)

    idx = np.argsort(-eigenvalues)
    eigenvectors = eigenvectors[:, idx]
    eigenvectors = eigenvectors[:, :k]

    eigenfaces = np.dot(A, eigenvectors)

    # normalize safely
    eigenfaces = eigenfaces / np.linalg.norm(eigenfaces, axis=0)

    # ensure real values (extra safety)
    eigenfaces = eigenfaces.real

    return mean_face, eigenfaces


def project_faces(X, mean_face, eigenfaces):
    A = X - mean_face
    return np.dot(eigenfaces.T, A).real