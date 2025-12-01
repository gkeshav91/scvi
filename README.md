Here is a professional, structured `README.md` tailored to your project. I have organized it to highlight the migration from TensorFlow to PyTorch and showcase your specific results on the CORTEX dataset.

**Note:** For the images to display correctly on GitHub, you should ensure the two PNG files are inside a folder named `data` (or similar) in your repository, matching the relative paths used below.

-----

# scVI-PyTorch: Modern Implementation from Scratch

This repository contains a complete re-implementation of the **Single-cell Variational Inference (scVI)** model using **PyTorch**.

##  Dataset: Mouse Cortex (Zeisel)

The model was trained and evaluated on the classic **CORTEX dataset** (Zeisel et al., 2015).

  * **Total Cells:** 3,005
  * **Total Genes:** 19,982
  * **Preprocessing:** Feature selection was performed to retain the top **558 Highly Variable Genes (HVGs)** based on variance.
  * **Classes:** 7 distinct cell types (Interneurons, Astrocytes, Oligodendrocytes, etc.).

##  Model Architecture

This implementation features:

  * **Conditional VAE:** Decoder conditioned on Batch IDs for technical batch correction.
  * **ZINB Loss:** Custom Zero-Inflated Negative Binomial loss function implemented from scratch in PyTorch.
  * **Probabilistic Encoder:** Encodes library size ($l$) and biological latent state ($z$) separately.
  * **KL Warmup:** Annealing of the KL divergence term during training to prevent posterior collapse.

##  Training Configuration

  * **Epochs:** 250
  * **Batch Size:** 128
  * **Optimizer:** Adam (`lr=0.001`, `epsilon=0.01` for stability)
  * **Weight Init:** Customized small-variance initialization (`std=0.01`) to match the original paper's stability requirements.

##  Results

The model achieves strong clustering performance, effectively separating biological cell types in the 10-dimensional latent space.

### Clustering Metrics

Evaluated on the latent representation ($z$) using K-Means:

| Metric | Score | Interpretation |
| :--- | :--- | :--- |
| **Adjusted Rand Index (ARI)** | **0.6243** | Strong agreement with ground truth labels. |
| **Normalized Mutual Info (NMI)** | **0.6909** | High correlation between clusters and labels. |
| **Silhouette Score** | **0.2097** | Moderate separation distance between clusters. |

### Visualizations

#### 1\. Latent Space Projection (t-SNE)

The latent space shows distinct separation of the 7 cell types.
![t-SNE Plot](/workspace/projects/scvi/data/tsne_plot.png)

#### 2\. Differential Expression (Bayes Factors)

Below is the distribution of Bayes Factors for differential expression analysis between two clusters (Oligodendrocytes vs Pyramidal CA1). The model successfully identifies marker genes (statistically significant BF \> 3 or \< -3).
![DE Plot](/workspace/projects/scvi/data/DE_plot.png)

## References

  * **Original Paper:** Lopez, R., Regier, J., Cole, M. B., Jordan, M. I., & Yosef, N. (2018). "Deep generative modeling for single-cell transcriptomics." *Nature Methods*.
  * **Original Code:** [YosefLab/scvi-tools](https://github.com/scverse/scvi-tools) (TensorFlow implementation).
