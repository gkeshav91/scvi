import os
import numpy as np
from helper import download_data, load_and_process_data, show_tSNE, cluster_analysis
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from model import ScVIDataset, SCVI_VAE, zinb_loss, weights_init, get_bayes_factors
import torch
import matplotlib.pyplot as plt


#-----------------download data-----------------------
data_path = "/workspace/projects/scvi/data/"
os.chdir(data_path)
file_name = "expression.bin"
file_path = os.path.join(data_path, file_name)
if not os.path.exists(file_path):
    download_data(data_path)

#-----------------experiment setup-----------------------
BATCH_SIZE = 128
test_size = 0.1
LATENT_DIM = 10
HIDDEN_DIM = 128
LEARNING_RATE = 0.001
EPOCHS = 250

X, labels, gene_names, batches, cell_types = load_and_process_data(file_path)
n_batches = len(np.unique(batches))
print(X.shape)

X_train, X_test, y_train, y_test, b_train, b_test = train_test_split( X, labels, batches, random_state=0, test_size=test_size, stratify=labels )
train_dataset = ScVIDataset(X_train, y_train, b_train)
test_dataset = ScVIDataset(X_test, y_test, b_test)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

batch = next(iter(train_loader))
print(f"Batch shape: {batch['x'].shape}")

l_means = []; l_vars = [];
print(f"Calculating priors for {n_batches} batches...")
for i in range(n_batches):
    mask = (b_train == i)
    if np.sum(mask) > 0:
        batch_data = X_train[mask]
        # Log Library Size
        log_counts = np.log(np.sum(batch_data, axis=1) + 1e-8)
        l_means.append(np.mean(log_counts))
        l_vars.append(np.var(log_counts))
    else:
        # Fallback if a batch is not in training set
        l_means.append(0.0)
        l_vars.append(1.0)

print(f"l_means: {l_means}")
print(f"l_vars: {l_vars}")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SCVI_VAE(input_dim=X.shape[1],n_batches=n_batches,latent_dim=LATENT_DIM,hidden_dim=HIDDEN_DIM,l_means=l_means,l_vars=l_vars).to(DEVICE)
model.apply(weights_init)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, eps=0.01)

#-----------------continue training-----------------------

print(f"Starting training on {DEVICE}...")

def train_epoch(model, train_loader, optimizer, device, kl_weight, print_epoch=False):
    model.train()
    running_loss = 0.0
    for batch in train_loader:
        x = batch['x'].to(device)
        b = batch['batch'].to(device)
        
        optimizer.zero_grad()
        out = model(x, b)

        # 1. Reconstruction Loss
        recon_loss = zinb_loss(x, out['px_rate'], out['px_r'], out['px_dropout'])   
        # 2. KL Divergence (Z)
        kl_z = -0.5 * torch.sum(1 + torch.log(out['qz_v'] + 1e-8) - out['qz_m'].pow(2) - out['qz_v'])        
        # 3. KL Divergence (Library)
        ql_m, ql_v = out['ql_m'], out['ql_v']
        pl_m, pl_v = out['prior_l_m'], out['prior_l_v']
        kl_l = 0.5 * torch.sum( torch.log(pl_v) - torch.log(ql_v) +  (ql_v + (ql_m - pl_m).pow(2)) / pl_v  - 1 )
        
        loss = recon_loss + (kl_weight * kl_z) + kl_l

        if print_epoch < 0:
            print(f"Recon Loss at this point is: {recon_loss:.4f}")
            print(f"px_rate: {torch.mean(out['px_rate']).item():.4f}")
            print(f"px_r: {torch.mean(out['px_r']).item():.4f}")
            print(f"px_dropout: {torch.mean(out['px_dropout']).item():.4f}")
            print(f"ql_m: {torch.mean(out['ql_m']).item():.4f}")
            print(f"ql_v: {torch.mean(out['ql_v']).item():.4f}")
            print(f"kl_z loss is: {kl_z:.4f}")
            print(f"kl_l loss is: {kl_l:.4f}")
            print(f"recon_loss is: {recon_loss:.4f}")
            print(f"total loss is: {loss:.4f}")


        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    return (running_loss/len(train_loader))

def get_latent_representation(model, data_loader, device):
    model.eval()
    latents = []; labels = []
    with torch.no_grad():
        for batch in data_loader:
            x = batch['x'].to(device)
            b = batch['batch'].to(device) 
            out = model(x, b)
            z_mean = out['qz_m'].cpu().numpy()
            latents.append(z_mean)
            labels.append(batch['y'].numpy())
    return np.concatenate(latents), np.concatenate(labels)

#----------------------------------------

for epoch in range(EPOCHS):
    kl_weight = min(1.0, epoch / 20.0)
    print_epoch = (epoch % 25 == 0)
    training_loss = train_epoch(model, train_loader, optimizer, DEVICE, kl_weight, print_epoch)
    if (print_epoch):
        print(f"Epoch {epoch:03d} | Training Loss: {training_loss:.4f}")
        z_all, y_all = get_latent_representation(model, test_loader, DEVICE)
        cluster_analysis(z_all, y_all)

z_all, y_all = get_latent_representation(model, train_loader, DEVICE)
cluster_analysis(z_all, y_all)
show_tSNE(z_all, y_all, save_path="tsne_plot.png")


#-----------------further analysis -----------------------


# 1. Define the Groups (Oligodendrocytes vs Pyramidal CA1)
# You need to know the ID for these. Check your cell_types array.
# For Zeisel dataset: Oligo is often ID 4, Pyramidal CA1 is ID 5 (check unique print)
group_a_id = 4 
group_b_id = 5

print(f"Comparing Cluster {group_a_id} vs Cluster {group_b_id}...")

# 2. Select Cells
idx_a = np.where(y_train == group_a_id)[0]
idx_b = np.where(y_train == group_b_id)[0]

# Subsample if groups are too large (to speed up)
# The original code used 200 and 400 cells
if len(idx_a) > 200: idx_a = np.random.choice(idx_a, 200, replace=False)
if len(idx_b) > 200: idx_b = np.random.choice(idx_b, 200, replace=False)

# Get Data
data_a = X_train[idx_a]
data_b = X_train[idx_b]
batch_a = b_train[idx_a] # If using batch correction
batch_b = b_train[idx_b]

# 3. Calculate Bayes Factors
bf = get_bayes_factors(model, data_a, data_b, batch_a, batch_b)

plt.figure(figsize=(8, 5))
plt.hist(bf, bins=50)
plt.xlabel("Bayes Factor (Log Odds)")
plt.ylabel("Count of Genes")
plt.title(f"DE: Cluster {group_a_id} vs {group_b_id}")
plt.axvline(3, color='r', linestyle='--', label='Significant (Higher in A)')
plt.axvline(-3, color='g', linestyle='--', label='Significant (Higher in B)')
plt.legend()
plt.savefig("DE_plot.png", bbox_inches='tight', dpi=300)
print(f"Plot saved successfully to: DE_plot.png")
plt.show()

# 5. Check Specific Marker Genes
# (Example: Thy1 and Mbp are markers in brain tissue)
markers = ["Thy1", "Mbp"]

for gene in markers:
    if gene in gene_names:
        idx = np.where(gene_names == gene)[0][0]
        score = bf[idx]
        significance = "Significant" if abs(score) > 3 else "Not Significant"
        direction = f"Higher in Cluster {group_a_id}" if score > 0 else f"Higher in Cluster {group_b_id}"
        print(f"Gene: {gene}, BF: {score:.2f} ({significance}, {direction})")
    else:
        print(f"Gene {gene} not found in selected genes.")

#----------------------------------------
