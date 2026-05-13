import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv('data/filtered.tsv.gz', sep='\t')
# The column names might have spaces or be strings, let's make sure we access them as strings
df.columns = df.columns.str.strip()

labels = pd.read_csv('data/class.tsv', header=None)[0]

# Extract XBP1 (4404) and GATA3 (4359)
# Assuming 4359 is GATA3 and 4404 is XBP1
X_gata3 = df['4359'].values
Y_xbp1 = df['4404'].values

# Create figure
plt.figure(figsize=(8, 6))

# Plot scatter
colors = np.where(labels == 1, 'red', 'blue')
plt.scatter(X_gata3, Y_xbp1, c=colors, alpha=0.7)
plt.xlabel('GATA3 expression')
plt.ylabel('XBP1 expression')
plt.title('Scatter plot of XBP1 vs GATA3')
plt.savefig('scatter_xbp1_gata3.png')
plt.close()

# "Run PCA on the matrix and project these 2-D points on PC1. Generate Figure 1c."
data_2d = np.column_stack((X_gata3, Y_xbp1))

# PCA with numpy
data_2d_centered = data_2d - np.mean(data_2d, axis=0)
U, S, Vt = np.linalg.svd(data_2d_centered, full_matrices=False)
pc1_direction = Vt[0, :]
data_pca1 = np.dot(data_2d_centered, pc1_direction)

# Project onto PC1
data_projected = np.outer(data_pca1, pc1_direction) + np.mean(data_2d, axis=0)

plt.figure(figsize=(8, 6))
plt.scatter(data_projected[:, 0], data_projected[:, 1], c=colors, alpha=0.7)
plt.xlabel('GATA3 expression (PC1 projection)')
plt.ylabel('XBP1 expression (PC1 projection)')
plt.title('Projection of 2D points on PC1')
plt.savefig('pca_pc1.png')
plt.close()

# PCA on full dataset just in case
data_full = df.values
data_full_centered = data_full - np.mean(data_full, axis=0)
U_full, S_full, Vt_full = np.linalg.svd(data_full_centered, full_matrices=False)
data_full_pca = np.dot(data_full_centered, Vt_full.T[:, :2])

plt.figure(figsize=(8, 6))
plt.scatter(data_full_pca[:, 0], data_full_pca[:, 1], c=colors, alpha=0.7)
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('PCA on full expression matrix')
plt.savefig('pca_full.png')
plt.close()

print("PCA analysis complete. Plots generated.")

