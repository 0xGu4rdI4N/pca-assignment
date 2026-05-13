import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv('data/filtered.tsv.gz', sep='\t')
df.columns = df.columns.str.strip()

labels = pd.read_csv('data/class.tsv', header=None)[0]

# Extract XBP1 (4404) and GATA3 (4359)
X_gata3 = df['4359'].values
Y_xbp1 = df['4404'].values

colors = np.where(labels == 1, 'red', 'black')

# 1a. Scatter plot
plt.figure(figsize=(6, 6))
plt.scatter(X_gata3, Y_xbp1, c=colors, alpha=0.7, edgecolors='none')
plt.xlabel('GATA3 expression')
plt.ylabel('XBP1 expression')
plt.title('a', loc='left', fontweight='bold')
# plt.savefig('scatter_xbp1_gata3.png')
plt.show()

# "Run PCA on the matrix and project these 2-D points on PC1. Generate Figure 1c."
data_2d = np.column_stack((X_gata3, Y_xbp1))

# PCA with numpy
data_2d_centered = data_2d - np.mean(data_2d, axis=0)
U, S, Vt = np.linalg.svd(data_2d_centered, full_matrices=False)
pc1_direction = Vt[0, :]
data_pca1 = np.dot(data_2d_centered, pc1_direction)

# 1c. 1D Projection (Strip plot with jitter)
plt.figure(figsize=(6, 4))
np.random.seed(42) # for reproducible jitter

def plot_jitter(x, y_center, color_array):
    jitter = np.random.uniform(-0.15, 0.15, size=len(x))
    plt.scatter(x, np.full_like(x, y_center) + jitter, c=color_array, alpha=0.7, edgecolors='none')

# Plot ER+ (1)
plot_jitter(data_pca1[labels == 1], 1, 'red')
# Plot ER- (0)
plot_jitter(data_pca1[labels == 0], 2, 'black')
# Plot All
plot_jitter(data_pca1, 3, colors)

plt.yticks([1, 2, 3], ['ER+', 'ER-', 'All'])
plt.xlabel('PC1')
plt.title('c', loc='left', fontweight='bold')
# plt.savefig('pca_pc1.png')
plt.show()

print("PCA analysis complete. Plots generated.")
