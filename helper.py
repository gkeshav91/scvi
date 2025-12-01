import urllib.request
from tqdm import tqdm
import pandas as pd
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score
from sklearn.cluster import KMeans

def download_data(data_path):
    url = "https://storage.googleapis.com/linnarsson-lab-www-blobs/blobs/cortex/expression_mRNA_17-Aug-2014.txt"
    r = urllib.request.urlopen(url)
    total_size = int(r.headers.get('content-length'))/1000

    def readIter(f, blocksize=1000):
        """Given a file 'f', returns an iterator that returns bytes of
        size 'blocksize' from the file, using read()."""
        while True:
            data = f.read(blocksize)
            if not data: break
            yield data

    with open('expression.bin', 'wb') as f:
        for data in tqdm(readIter(r), total=total_size, unit='KB', unit_scale=False):
            f.write(data)

    print("Download complete.")


def load_and_process_data(filepath="expression.bin"):
    # Load and transpose (Rows=Cells, Cols=Genes)
    df = pd.read_csv(filepath, sep="\t", low_memory=False).T
    clusters = np.array(df[7], dtype=str)[2:]
    cell_types, labels = np.unique(clusters, return_inverse=True)    
    raw_counts = df.iloc[2:, 10:].values.astype(np.float32) 
    gene_names = df.iloc[0, 10:].values.astype(str)
    gene_variances = np.std(raw_counts, axis=0)
    top_genes_idx = gene_variances.argsort()[-558:][::-1]
    counts_subset = raw_counts[:, top_genes_idx]
    genes_subset = gene_names[top_genes_idx]
    batch_indices = np.zeros(counts_subset.shape[0], dtype=int)
    return counts_subset, labels, genes_subset, batch_indices, cell_types

def show_tSNE(latent, labels, save_path="tsne_plot.png"):
    print("Running t-SNE (this might take a few seconds)...")
    
    # Modern defaults: init='pca' helps convergence, learning_rate='auto'
    tsne = TSNE(n_components=2, init='pca', learning_rate='auto', random_state=0)
    tsne_result = tsne.fit_transform(latent)
    
    plt.figure(figsize=(8, 8))
    
    # We loop through unique labels to create a proper legend
    unique_labels = np.unique(labels)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
    
    for i, label in enumerate(unique_labels):
        # Filter points for this label
        mask = (labels == label)
        plt.scatter(
            tsne_result[mask, 0], 
            tsne_result[mask, 1], 
            color=colors[i], 
            label=f"Cluster {label}", 
            s=10, 
            alpha=0.8
        )
        
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.title("Latent Space (t-SNE)")
    plt.axis("off")
    plt.tight_layout()
    plt.show()
    if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            print(f"Plot saved successfully to: {save_path}")

def cluster_analysis(z_all, y_all):
    # K-Means clustering on latent space
    n_clusters = len(np.unique(y_all))
    kmeans = KMeans(n_clusters=n_clusters, random_state=0)
    y_pred = kmeans.fit_predict(z_all)
    sil = silhouette_score(z_all, y_all)
    ari = adjusted_rand_score(y_all, y_pred)
    nmi = normalized_mutual_info_score(y_all, y_pred)
    print(f"Silhouette Score: {sil:.4f}")
    print(f"Adjusted Rand Index: {ari:.4f}")
    print(f"Normalized Mutual Info: {nmi:.4f}")


