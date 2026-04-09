import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import joblib

# CONFIG
N_COMPONENTS = 150
N_DISPLAY = 25

# LOAD + PREPROCESS
X = np.load('datasets/olivetti_faces.npy').reshape(400, -1)
mean_face = X.mean(axis=0)
X_centered = X - mean_face

# PCA
pca = PCA(n_components=N_COMPONENTS).fit(X_centered)
eigenfaces = pca.components_.reshape(N_COMPONENTS, 64, 64)

# EIGENFACES VIS
fig, axes = plt.subplots(N_DISPLAY//5, 5, figsize=(10, 6))
for i, ax in enumerate(axes.flat):
    ax.imshow(eigenfaces[i], cmap='gray', vmin=-0.05, vmax=0.05)
    ax.set_title(i+1, fontsize=8)
    ax.axis('off')
plt.suptitle(f"Top {N_DISPLAY} Eigenfaces")
plt.tight_layout(); plt.show()

# MEAN FACE
plt.imshow(mean_face.reshape(64,64), cmap='gray')
plt.title("Mean Face"); plt.axis('off'); plt.show()

# RECONSTRUCTION
x = X[0].reshape(1, -1)
recon = pca.inverse_transform(pca.transform(x)).reshape(64,64)

plt.figure(figsize=(6,3))
plt.subplot(1,2,1); plt.title("Original")
plt.imshow(x.reshape(64,64), cmap='gray'); plt.axis('off')

plt.subplot(1,2,2); plt.title(f"Reconstructed ({N_COMPONENTS})")
plt.imshow(recon, cmap='gray'); plt.axis('off')

plt.tight_layout(); plt.show()

# EXPLAINED VARIANCE

explained = pca.explained_variance_ratio_
cumulative = np.cumsum(explained)

plt.figure(figsize=(8,5))

plt.plot(explained, label="Individual Variance")
plt.plot(cumulative, label="Cumulative Variance")

plt.xlabel("Number of Components")
plt.ylabel("Variance Explained")
plt.title("Explained Variance by PCA Components")
plt.legend()

plt.grid()
plt.show()

# SAVE
joblib.dump(pca, "pca_model.pkl")
joblib.dump(mean_face, "mean_face.pkl")