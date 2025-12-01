#!/opt/python/3.10/bin/python3
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
import numpy as np

#################################################

class ScVIDataset(Dataset):
    def __init__(self, counts, labels, batch_indices):
        self.counts = torch.from_numpy(counts).float()
        self.labels = torch.from_numpy(labels).long()
        self.batch_indices = torch.from_numpy(batch_indices).long()

    def __len__(self):
        return len(self.counts)

    def __getitem__(self, idx):
        return {
            'x': self.counts[idx],
            'y': self.labels[idx],
            'batch': self.batch_indices[idx]
        }

#################################################

def zinb_loss(x, mean, inverse_dispersion, dropout_logits, eps=1e-8):
    """
    Standard ZINB Loss (Negative Log Likelihood).
    Strictly matched to the original TensorFlow scVI implementation.

    Summary
    t1-t4: "How likely is this count biologically?"
    case_non_zero: "Probability of Biology AND No Dropout."
    case_zero: "Probability of (Dropout OR (Biology AND No Dropout))."
    mask: Apply the correct logic to each cell.    

    Math: $P(0) = \pi + (1-\pi)P_{NB}(0)$
    Log Code: We need to calculate $\log(\pi + (1-\pi)NB)$.
    Adding numbers inside a logarithm is hard for computers (LogSumExp). The complex line F.softplus(dropout_logits - nb_log_prob ...) is a specific algebraic simplification of the LogSumExp trick to calculate this sum without crashing the computer.    
    
    """
    # 1. Terms for the Negative Binomial Log Probability (for x > 0)
    theta = inverse_dispersion
    
    t1 = torch.lgamma(x + theta + eps) - torch.lgamma(theta + eps) - torch.lgamma(x + 1)
    t2 = (theta + eps) * torch.log(theta + eps)
    t3 = x * torch.log(mean + eps)
    t4 = -(x + theta + eps) * torch.log(mean + theta + eps)
    
    nb_log_prob = t1 + t2 + t3 + t4

    # 2. Terms for the Zero Probability (NB(0)) specifically
    # TF Code: theta * tf.log(theta + eps) - theta * tf.log(theta + mu + eps)
    nb_zero_log_prob = (theta + eps) * torch.log(theta + eps) - (theta + eps) * torch.log(theta + mean + eps)
    
    # 3. Zero Inflation Log-Sum-Exp Logic
    # We want: Log( Pi + (1-Pi) * NB(0) )
    # This simplifies to: Softplus(Pi_logit + NB(0)_log) - Softplus(Pi_logit)
    # Note: dropout_logits is 'pi' in the paper.
    
    # TF formulation: Softplus(-pi + nb_zero) - Softplus(-pi)
    # Note on signs: TF uses -pi because their definition of softplus logic might differ slightly or they are modeling (1-pi).
    # Let's derive purely:
    # Log( sigmoid(p) + sigmoid(-p)*exp(nb) )
    # = Softplus(p - nb) - Softplus(-p) ... No wait, let's stick to the verified TF algebra:
    
    # Original TF: case_zero = tf.nn.softplus(- pi + theta * tf.log(theta) - theta * tf.log(theta + mu)) - tf.nn.softplus( - pi)
    
    softplus_pi = F.softplus(-dropout_logits)
    
    case_zero = F.softplus(-dropout_logits + nb_zero_log_prob) - softplus_pi
    case_non_zero = -softplus_pi + nb_log_prob
    
    # 4. Masking
    mask = (x < eps).float()
    res = mask * case_zero + (1 - mask) * case_non_zero
    
    return -torch.sum(res)
# ==========================================
# 4. MODEL ARCHITECTURE
# ==========================================

def weights_init(m):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, mean=0, std=0.01)
        nn.init.constant_(m.bias, 0)

class Encoder(nn.Module):
    def __init__(self, input_dim, latent_dim, hidden_dim, dropout_rate=0.1):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(dropout_rate)
        
        # Latent Z (Biological State)
        self.z_mean = nn.Linear(hidden_dim, latent_dim)
        self.z_log_var = nn.Linear(hidden_dim, latent_dim)
        
        # Latent L (Library Size) - Scalar per cell
        self.l_mean = nn.Linear(hidden_dim, 1)
        self.l_log_var = nn.Linear(hidden_dim, 1)
        
    def forward(self, x):
        h = torch.log1p(x) # Log(count+1) input
        h = self.dropout(F.relu(self.bn1(self.fc1(h))))
        h = self.dropout(F.relu(self.bn2(self.fc2(h))))
        
        qz_m = self.z_mean(h)
        qz_v = torch.exp(self.z_log_var(h))
        ql_m = self.l_mean(h)
        ql_v = torch.exp(self.l_log_var(h))
        return qz_m, qz_v, ql_m, ql_v

class Decoder(nn.Module):
    def __init__(self, input_dim, latent_dim, n_batches, hidden_dim):
        super().__init__()
        # Conditional Input: Z + Batch_One_Hot
        self.fc1 = nn.Linear(latent_dim + n_batches, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        
        self.px_scale = nn.Linear(hidden_dim, input_dim) 
        self.px_dropout = nn.Linear(hidden_dim, input_dim) 
        
    def forward(self, z, batch_one_hot):
        z_cat = torch.cat([z, batch_one_hot], dim=-1)
        h = F.relu(self.bn1(self.fc1(z_cat)))
        h = F.relu(self.bn2(self.fc2(h)))
        
        px_scale = torch.softmax(self.px_scale(h), dim=-1) # Scale sums to 1
        px_dropout = self.px_dropout(h) # Logits
        return px_scale, px_dropout

class SCVI_VAE(nn.Module):
    def __init__(self, input_dim, n_batches=1, latent_dim=10, hidden_dim=128,
                 l_means=None, l_vars=None):
        super().__init__()
        self.n_batches = n_batches
        self.input_dim = input_dim
        
        # Register Batch Priors (Buffers = Not optimized, just stored)
        if l_means is None: l_means = torch.zeros(n_batches)
        if l_vars is None: l_vars = torch.ones(n_batches)
        self.register_buffer('l_means', torch.as_tensor(l_means).float())
        self.register_buffer('l_vars', torch.as_tensor(l_vars).float())
        
        self.encoder = Encoder(input_dim, latent_dim, hidden_dim)
        self.decoder = Decoder(input_dim, latent_dim, n_batches, hidden_dim)
        
        # Dispersion (Gene specific parameter)
        self.px_r = nn.Parameter(torch.randn(input_dim))

    def reparameterize(self, mu, var):
        std = torch.sqrt(var + 1e-8)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, batch_ind=None):
        if batch_ind is None:
            batch_ind = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)

        # Encode
        qz_m, qz_v, ql_m, ql_v = self.encoder(x)
        z = self.reparameterize(qz_m, qz_v)
        library = self.reparameterize(ql_m, ql_v)
        
        # Decode
        batch_one_hot = F.one_hot(batch_ind, num_classes=self.n_batches).float()
        px_scale, px_dropout = self.decoder(z, batch_one_hot)
        
        # Reconstruct
        px_rate = px_scale * torch.exp(library)
        px_r = torch.exp(self.px_r) # Dispersion > 0
        
        # Get Priors for this batch
        prior_l_m = F.embedding(batch_ind, self.l_means.unsqueeze(1))
        prior_l_v = F.embedding(batch_ind, self.l_vars.unsqueeze(1))
        
        return {
            'px_rate': px_rate, 'px_r': px_r, 'px_dropout': px_dropout,
            'qz_m': qz_m, 'qz_v': qz_v,
            'ql_m': ql_m, 'ql_v': ql_v,
            'prior_l_m': prior_l_m, 'prior_l_v': prior_l_v,
            'z': z
        }
    
    def get_imputation(self, x, batch_ind=None):
        """Returns denoised expression and zero probabilities"""
        with torch.no_grad():
            out = self.forward(x, batch_ind)
            rate = out['px_rate']
            dropout_logits = out['px_dropout']
            r = out['px_r']
            
            dropout_prob = torch.sigmoid(dropout_logits)
            nb_zero_prob = torch.pow(r / (r + rate + 1e-8), r)
            zero_prob = dropout_prob + (1 - dropout_prob) * nb_zero_prob
            return rate, zero_prob


def get_bayes_factors(model, X_a, X_b, batch_a=None, batch_b=None, n_samples=100):
    """
    Computes the Bayes Factor for Differential Expression between two groups.
    
    Args:
        model: Trained SCVI_VAE model
        X_a: Tensor of expression data for Group A (cells x genes)
        X_b: Tensor of expression data for Group B (cells x genes)
        batch_a: Batch indices for Group A (optional)
        batch_b: Batch indices for Group B (optional)
        n_samples: Number of posterior samples to draw per cell
        
    Returns:
        bayes_factors: Array of shape (n_genes,)
    """
    model.eval()
    device = next(model.parameters()).device
    
    # Ensure inputs are tensors on the correct device
    X_a = torch.as_tensor(X_a).float().to(device)
    X_b = torch.as_tensor(X_b).float().to(device)
    
    # Handle batch indices (default to 0 if None)
    if batch_a is None: batch_a = torch.zeros(X_a.shape[0], dtype=torch.long).to(device)
    else: batch_a = torch.as_tensor(batch_a).long().to(device)
        
    if batch_b is None: batch_b = torch.zeros(X_b.shape[0], dtype=torch.long).to(device)
    else: batch_b = torch.as_tensor(batch_b).long().to(device)

    with torch.no_grad():
        # --- 1. Get Posterior Samples for Group A ---
        # Encoder: q(z|x)
        qz_m_a, qz_v_a, _, _ = model.encoder(X_a)

        # Sample z (n_samples times per cell)
        # Shape: (n_samples, n_cells_a, latent_dim)
        z_a_samples = []
        for _ in range(n_samples):
            z = model.reparameterize(qz_m_a, qz_v_a)
            z_a_samples.append(z.unsqueeze(0))
        z_a = torch.cat(z_a_samples, dim=0) # (samples, cells, latent)
        
        # Flatten for Decoder: (samples*cells, latent)
        z_a_flat = z_a.view(-1, z_a.shape[-1])
        batch_a_flat = batch_a.repeat(n_samples) # Repeat batch indices
        batch_a_onehot = torch.nn.functional.one_hot(batch_a_flat, model.n_batches).float()

        # Decode to get Scale (Normalized Expression)
        # Note: We compare SCALES (proportions), not raw counts, to be library-size independent
        scale_a, _ = model.decoder(z_a_flat, batch_a_onehot)
        scale_a = scale_a.view(n_samples, X_a.shape[0], -1) # Restore shape

        # --- 2. Get Posterior Samples for Group B ---
        qz_m_b, qz_v_b, _, _ = model.encoder(X_b)
        
        z_b_samples = []
        for _ in range(n_samples):
            z = model.reparameterize(qz_m_b, qz_v_b)
            z_b_samples.append(z.unsqueeze(0))
        z_b = torch.cat(z_b_samples, dim=0)
        
        z_b_flat = z_b.view(-1, z_b.shape[-1])
        batch_b_flat = batch_b.repeat(n_samples)
        batch_b_onehot = torch.nn.functional.one_hot(batch_b_flat, model.n_batches).float()
        
        scale_b, _ = model.decoder(z_b_flat, batch_b_onehot)
        scale_b = scale_b.view(n_samples, X_b.shape[0], -1)

    # --- 3. Compute Probabilities (P(A > B)) ---
    # We want to compare random pairs from A and B.
    # To save memory, we calculate mean probabilities over the samples directly.
    # Let's take the mean expression per cell across samples first
    # This simplifies the comparison to: "Is the average estimate for cell_i in A > cell_j in B?"
    # (Or you can keep all samples for a fully Bayesian treatment, but it's memory heavy)
    # Approach matching original code logic (Pairwise comparison of flattened samples):
    # Flatten everything to (Total_Samples_A, Genes) and (Total_Samples_B, Genes)
    samples_a = scale_a.reshape(-1, scale_a.shape[-1]).cpu().numpy()
    samples_b = scale_b.reshape(-1, scale_b.shape[-1]).cpu().numpy()
    
    # Randomly pair them up to estimate probability
    # We pick M_p random indices
    M_p = 100000
    idx_a = np.random.choice(samples_a.shape[0], size=M_p)
    idx_b = np.random.choice(samples_b.shape[0], size=M_p)
    
    set_a_val = samples_a[idx_a]
    set_b_val = samples_b[idx_b]

    # Probability that A > B
    # Boolean matrix (M_p, n_genes), then mean over pairs
    p_a_greater = np.mean(set_a_val > set_b_val, axis=0)
    # Clip to avoid log(0)
    p_a_greater = np.clip(p_a_greater, 1e-5, 1 - 1e-5)
    # --- 4. Bayes Factor --- # log(P / (1-P))
    bayes_factor = np.log(p_a_greater) - np.log(1 - p_a_greater)
    
    return bayes_factor