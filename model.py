# model.py
# GraphMCHAN: Multi-Channel Heterogeneous Attention Network
# with vMF Hyperspherical Variational Encoder and Relation-Aware KAN Expert Routing
 
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from hyperspherical_vae.distributions import VonMisesFisher, HypersphericalUniform
 
import args
 
 
def glorot_init(input_dim, output_dim):
    """Xavier/Glorot uniform initialization."""
    init_range = np.sqrt(6.0 / (input_dim + output_dim))
    initial = torch.rand(input_dim, output_dim) * 2 * init_range - init_range
    return nn.Parameter(initial)
 
 
##############################################################################################################
# 1. Multi-Channel Heterogeneous Attention Layer (MCHA Layer)
##############################################################################################################
 
class MCHALayer(nn.Module):
    """
    Core encoder building block of GraphMCHAN.
    Processes three entity types (miRNA, lncRNA, Disease) in a single forward pass
    with independent type-specific projection matrices and sparse attention over
    existing edges. Memory complexity is proportional to the number of known
    associations rather than the square of the node count.
    """
 
    def __init__(self, input_dim, output_dim, adj_dict, num_m, num_l, num_d,
                 activation=F.relu, num_heads=None, **kwargs):
        super(MCHALayer, self).__init__(**kwargs)
 
        if num_heads is None:
            num_heads = args.num_heads
 
        # output_dim=1 (concentration layer) degrades to single head
        if output_dim < num_heads or output_dim % num_heads != 0:
            num_heads = 1
        self.num_heads = num_heads
        self.head_dim = output_dim // num_heads
        self.output_dim = output_dim
 
        # Entity-specific projection matrices (one set per head)
        self.W_m_heads = nn.ParameterList([glorot_init(input_dim, self.head_dim) for _ in range(num_heads)])
        self.W_l_heads = nn.ParameterList([glorot_init(input_dim, self.head_dim) for _ in range(num_heads)])
        self.W_d_heads = nn.ParameterList([glorot_init(input_dim, self.head_dim) for _ in range(num_heads)])
 
        # Entity-specific output projections + residual connection
        self.out_proj_m = nn.Linear(output_dim, output_dim, bias=False)
        self.out_proj_l = nn.Linear(output_dim, output_dim, bias=False)
        self.out_proj_d = nn.Linear(output_dim, output_dim, bias=False)
 
        # Pre-extract sparse COO indices from adjacency matrices
        def dense_to_sparse_idx(adj_tensor):
            """Extract non-zero positions as (row, col) index pairs for sparse attention."""
            return (adj_tensor > 0).nonzero(as_tuple=False)
 
        self.register_buffer('sparse_idx_mm', dense_to_sparse_idx(adj_dict['mm']))
        self.register_buffer('sparse_idx_ll', dense_to_sparse_idx(adj_dict['ll']))
        self.register_buffer('sparse_idx_dd', dense_to_sparse_idx(adj_dict['dd']))
        self.register_buffer('sparse_idx_md', dense_to_sparse_idx(adj_dict['md']))
        self.register_buffer('sparse_idx_ld', dense_to_sparse_idx(adj_dict['ld']))
        self.register_buffer('sparse_idx_lm', dense_to_sparse_idx(adj_dict['lm']))
 
        self.activation = activation
        self.leakyrelu = nn.LeakyReLU(0.2)
 
        # Entity counts (dataset-specific)
        self.num_m = num_m
        self.num_l = num_l
        self.num_d = num_d
 
    def compute_sparse_attn(self, H_query, H_key, sparse_idx, n_query, n_key):
        """
        Sparse attention: computes attention scores only on existing edges,
        then aggregates via scatter-softmax.
 
        Args:
            H_query: (n_query, head_dim) — ℓ2-normalized query embeddings
            H_key:   (n_key,   head_dim) — ℓ2-normalized key embeddings
            sparse_idx: (nnz, 2) — [query_idx, key_idx] pairs with edges
        Returns:
            out: (n_query, head_dim) — aggregated messages
        """
        if sparse_idx.shape[0] == 0:
            return torch.zeros(n_query, H_key.size(1), device=H_query.device)
 
        row_idx = sparse_idx[:, 0]  # (nnz,)
        col_idx = sparse_idx[:, 1]  # (nnz,)
 
        # Dot-product similarity on edge endpoints
        H_q_sel = H_query[row_idx]  # (nnz, head_dim)
        H_k_sel = H_key[col_idx]    # (nnz, head_dim)
        e = self.leakyrelu((H_q_sel * H_k_sel).sum(dim=1))  # (nnz,)
 
        # Scatter softmax (numerically stable)
        e_max = torch.full((n_query,), float('-inf'), device=H_query.device)
        e_max.scatter_reduce_(0, row_idx, e, reduce='amax', include_self=True)
        exp_e = torch.exp(e - e_max[row_idx])
 
        denom = torch.zeros(n_query, device=H_query.device)
        denom.scatter_add_(0, row_idx, exp_e)
        denom = denom.clamp(min=1e-8)
 
        alpha = exp_e / denom[row_idx]  # (nnz,)
 
        # Weighted aggregation
        out = torch.zeros(n_query, H_key.size(1), device=H_query.device)
        alpha_expanded = alpha.unsqueeze(1).expand_as(H_k_sel)
        out.scatter_add_(0, row_idx.unsqueeze(1).expand_as(H_k_sel),
                         alpha_expanded * H_k_sel)
        return out
 
    def forward(self, X):
        X_m = X[0 : self.num_m]
        X_l = X[self.num_m : self.num_m + self.num_l]
        X_d = X[self.num_m + self.num_l :]
 
        head_out_m, head_proj_m = [], []
        head_out_l, head_proj_l = [], []
        head_out_d, head_proj_d = [], []
 
        for i in range(self.num_heads):
            # Entity-specific projection + hyperspherical normalization
            H_m = F.normalize(torch.mm(X_m, self.W_m_heads[i]), p=2, dim=1)
            H_l = F.normalize(torch.mm(X_l, self.W_l_heads[i]), p=2, dim=1)
            H_d = F.normalize(torch.mm(X_d, self.W_d_heads[i]), p=2, dim=1)
 
            # miRNA aggregation: from miRNA (KM), disease (Amd), lncRNA (Alm^T)
            agg_mm = self.compute_sparse_attn(H_m, H_m, self.sparse_idx_mm, self.num_m, self.num_m)
            agg_md = self.compute_sparse_attn(H_m, H_d, self.sparse_idx_md, self.num_m, self.num_d)
            sparse_idx_ml = self.sparse_idx_lm[:, [1, 0]]  # Transpose L×M to M×L view
            agg_ml = self.compute_sparse_attn(H_m, H_l, sparse_idx_ml, self.num_m, self.num_l)
            head_out_m.append(agg_mm + agg_md + agg_ml)
            head_proj_m.append(H_m)
 
            # lncRNA aggregation: from lncRNA (KL), disease (Ald), miRNA (Alm)
            agg_ll = self.compute_sparse_attn(H_l, H_l, self.sparse_idx_ll, self.num_l, self.num_l)
            agg_ld = self.compute_sparse_attn(H_l, H_d, self.sparse_idx_ld, self.num_l, self.num_d)
            agg_lm = self.compute_sparse_attn(H_l, H_m, self.sparse_idx_lm, self.num_l, self.num_m)
            head_out_l.append(agg_ll + agg_ld + agg_lm)
            head_proj_l.append(H_l)
 
            # Disease aggregation: from disease (KD), miRNA (Amd^T), lncRNA (Ald^T)
            agg_dd = self.compute_sparse_attn(H_d, H_d, self.sparse_idx_dd, self.num_d, self.num_d)
            sparse_idx_dm = self.sparse_idx_md[:, [1, 0]]
            agg_dm = self.compute_sparse_attn(H_d, H_m, sparse_idx_dm, self.num_d, self.num_m)
            sparse_idx_dl = self.sparse_idx_ld[:, [1, 0]]
            agg_dl = self.compute_sparse_attn(H_d, H_l, sparse_idx_dl, self.num_d, self.num_l)
            head_out_d.append(agg_dd + agg_dm + agg_dl)
            head_proj_d.append(H_d)
 
        # Multi-head concatenation + output projection + residual
        Out_m = self.activation(
            self.out_proj_m(torch.cat(head_out_m, dim=1)) + torch.cat(head_proj_m, dim=1)
        )
        Out_l = self.activation(
            self.out_proj_l(torch.cat(head_out_l, dim=1)) + torch.cat(head_proj_l, dim=1)
        )
        Out_d = self.activation(
            self.out_proj_d(torch.cat(head_out_d, dim=1)) + torch.cat(head_proj_d, dim=1)
        )
 
        return torch.cat([Out_m, Out_l, Out_d], dim=0)
 
 
##############################################################################################################
# 2. KAN Univariate Function (for Kolmogorov-Arnold decomposition)
##############################################################################################################
 
class SingleVarFunction(nn.Module):
    """Two-layer MLP implementing a univariate function R -> R16 -> R."""
 
    def __init__(self, hidden_dim=16):
        super(SingleVarFunction, self).__init__()
        self.fc1 = nn.Linear(1, hidden_dim, bias=False)
        self.fc2 = nn.Linear(hidden_dim, 1, bias=False)
 
    def forward(self, x):
        if x.dim() == 0:
            x = x.unsqueeze(0)
        if x.dim() == 1:
            x = x.unsqueeze(-1)
        h = F.relu(self.fc1(x))
        out = self.fc2(h)
        out = out.squeeze(-1)
        return out
 
 
##############################################################################################################
# 3. GraphMCHAN: Hyperspherical Variational Encoder with RAER-KAN
##############################################################################################################
 
class GraphMCHAN(nn.Module):
    """
    Graph Multi-Channel Heterogeneous Attention Network.
 
    A graph variational autoencoder (GVAE) with:
    - MCHA Layer encoder backbone (heterogeneous sparse attention)
    - von Mises-Fisher (vMF) prior on the unit hypersphere
    - Entity-independent Layer Normalization
    - Relation-Aware Expert Routing via KAN decomposition (RAER-KAN)
    """
 
    def __init__(self, adj_dict, device, num_m=2166, num_l=2657, num_d=1304):
        super(GraphMCHAN, self).__init__()
        self.n = args.n  # Total number of encoder branches
 
        # Entity counts for block indexing (dataset-specific)
        self.num_m = num_m
        self.num_l = num_l
        self.num_d = num_d
 
        # Encoder layers: two MCHA Layers per branch
        self.attn_layer1 = nn.ModuleList([
            MCHALayer(args.input_dim, args.hidden1_dim, adj_dict, num_m, num_l, num_d)
            for _ in range(self.n)
        ])
        self.attn_layer2 = nn.ModuleList([
            MCHALayer(args.hidden1_dim, args.hidden2_dim, adj_dict, num_m, num_l, num_d)
            for _ in range(self.n)
        ])
        # Concentration head: softplus(x) + 1 ensures κ > 1
        self.attn_kappa = nn.ModuleList([
            MCHALayer(args.hidden1_dim, 1, adj_dict, num_m, num_l, num_d,
                      activation=lambda x: F.softplus(x) + 1)
            for _ in range(self.n)
        ])
 
        # Entity-Independent Layer Normalization (shared across branches)
        self.ln_m1 = nn.LayerNorm(args.hidden1_dim)
        self.ln_l1 = nn.LayerNorm(args.hidden1_dim)
        self.ln_d1 = nn.LayerNorm(args.hidden1_dim)
        self.ln_m  = nn.LayerNorm(args.hidden2_dim)
        self.ln_l  = nn.LayerNorm(args.hidden2_dim)
        self.ln_d  = nn.LayerNorm(args.hidden2_dim)
 
        self.d = args.hidden2_dim  # Latent dimension
 
        # KAN inner functions ψ: per-branch, per-dimension univariate decomposition
        self.psi_functions = nn.ModuleList([
            nn.ModuleList([SingleVarFunction(hidden_dim=16) for _ in range(self.d)])
            for _ in range(self.n)
        ])
 
        # RAER: Relation-Aware Expert Routing
        # Three independent outer functions φ per branch, one for each relation type
        self.varphi_md = nn.ModuleList([SingleVarFunction(hidden_dim=16) for _ in range(self.n)])
        self.varphi_ld = nn.ModuleList([SingleVarFunction(hidden_dim=16) for _ in range(self.n)])
        self.varphi_lm = nn.ModuleList([SingleVarFunction(hidden_dim=16) for _ in range(self.n)])
 
        self.device = device
 
    def encode(self, X, t):
        """
        Encode features through branch t's MCHA Layers.
        Returns: mean direction μ on S^{d-1} and concentration κ.
        """
        X = X.to(self.device)
        hidden = self.attn_layer1[t](X)
 
        # Entity-independent LayerNorm after first MCHA Layer
        h_m = self.ln_m1(hidden[0 : self.num_m])
        h_l = self.ln_l1(hidden[self.num_m : self.num_m + self.num_l])
        h_d = self.ln_d1(hidden[self.num_m + self.num_l :])
        hidden_norm = torch.cat([h_m, h_l, h_d], dim=0)
 
        mean = self.attn_layer2[t](hidden_norm)
 
        # Entity-independent LayerNorm + hyperspherical projection
        mean_m = self.ln_m(mean[0 : self.num_m])
        mean_l = self.ln_l(mean[self.num_m : self.num_m + self.num_l])
        mean_d = self.ln_d(mean[self.num_m + self.num_l :])
        mean_final = F.normalize(torch.cat([mean_m, mean_l, mean_d], dim=0), p=2, dim=1)
 
        concentration = self.attn_kappa[t](hidden_norm)
        return mean_final.to(self.device), concentration.to(self.device)
 
    def reparameterize(self, mean, concentration):
        """Construct vMF posterior and uniform hyperspherical prior."""
        q_z = VonMisesFisher(mean.to(self.device), concentration.to(self.device))
        p_z = HypersphericalUniform(mean.size(1) - 1, device=self.device)
        return q_z, p_z
 
    def _compute_kan_context(self, mean_dir, t):
        """
        Compute KAN inner context S_t from branch t's global latent summary.
        S_t = Σ_s ψ_t^s(μ̄_s^(t))
        """
        Z_global = mean_dir.mean(dim=0)
        S_t = sum(self.psi_functions[t][s](Z_global[s]) for s in range(self.d))
        return S_t
 
    def _build_raer_adj(self, branches_data):
        """
        Assemble the predicted adjacency matrix from RAER-KAN outputs.
        Each relation type is routed independently across branches.
        """
        off_m = 0
        off_l = self.num_m
        off_d = self.num_m + self.num_l
        N = self.num_m + self.num_l + self.num_d
 
        pred_md = torch.zeros(self.num_m, self.num_d, device=self.device)
        pred_ld = torch.zeros(self.num_l, self.num_d, device=self.device)
        pred_lm = torch.zeros(self.num_l, self.num_m, device=self.device)
 
        for z_m, z_l, z_d, f_md, f_ld, f_lm in branches_data:
            pred_md += f_md * torch.mm(z_m, z_d.t())
            pred_ld += f_ld * torch.mm(z_l, z_d.t())
            pred_lm += f_lm * torch.mm(z_l, z_m.t())
 
        pred_md /= self.n
        pred_ld /= self.n
        pred_lm /= self.n
 
        # Assemble symmetric N×N matrix
        predicted_adj = torch.zeros(N, N, device=self.device)
        predicted_adj[off_m:off_l, off_d:]         = pred_md
        predicted_adj[off_d:,      off_m:off_l]    = pred_md.t()
        predicted_adj[off_l:off_d, off_d:]         = pred_ld
        predicted_adj[off_d:,      off_l:off_d]    = pred_ld.t()
        predicted_adj[off_l:off_d, off_m:off_l]    = pred_lm
        predicted_adj[off_m:off_l, off_l:off_d]    = pred_lm.t()
 
        return predicted_adj
 
    def forward(self, X):
        """Training forward pass with vMF sampling and RAER-KAN routing."""
        off_l = self.num_m
        off_d = self.num_m + self.num_l
        q_z_list, p_z_list = [], []
        branches_data = []
 
        for t in range(self.n):
            mean, concentration = self.encode(X, t)
            q_z, p_z = self.reparameterize(mean, concentration)
 
            # vMF reparameterized sampling with perturbation
            sampled_z = q_z.rsample()
            mean_norm = F.normalize(mean, dim=1)
            perturbed_mean = F.normalize(mean_norm + args.sample * sampled_z, dim=1)
 
            # Extract entity-specific embeddings
            z_m = perturbed_mean[0 : off_l]
            z_l = perturbed_mean[off_l : off_d]
            z_d = perturbed_mean[off_d :]
 
            # KAN context and relation-aware routing weights
            S_t = self._compute_kan_context(F.normalize(mean, dim=1), t)
            f_md = self.varphi_md[t](S_t) + 1
            f_ld = self.varphi_ld[t](S_t) + 1
            f_lm = self.varphi_lm[t](S_t) + 1
 
            branches_data.append((z_m, z_l, z_d, f_md, f_ld, f_lm))
            q_z_list.append(q_z)
            p_z_list.append(p_z)
 
        predicted_adj = self._build_raer_adj(branches_data)
        return predicted_adj, q_z_list, p_z_list
 
    def forward_deterministic(self, X):
        """Inference forward pass: uses mean direction μ directly, no sampling."""
        off_l = self.num_m
        off_d = self.num_m + self.num_l
        q_z_list, p_z_list = [], []
        branches_data = []
 
        for t in range(self.n):
            mean, concentration = self.encode(X, t)
            q_z, p_z = self.reparameterize(mean, concentration)
 
            mean_dir = F.normalize(mean, dim=1)
            z_m = mean_dir[0 : off_l]
            z_l = mean_dir[off_l : off_d]
            z_d = mean_dir[off_d :]
 
            S_t = self._compute_kan_context(mean_dir, t)
            f_md = self.varphi_md[t](S_t) + 1
            f_ld = self.varphi_ld[t](S_t) + 1
            f_lm = self.varphi_lm[t](S_t) + 1
 
            branches_data.append((z_m, z_l, z_d, f_md, f_ld, f_lm))
            q_z_list.append(q_z)
            p_z_list.append(p_z)
 
        predicted_adj = self._build_raer_adj(branches_data)
        return predicted_adj, q_z_list, p_z_list