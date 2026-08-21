import argparse
import os
import random
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.optim import Adam

import args
from model import GraphMCHAN
from sklearn.metrics import roc_auc_score, average_precision_score


def set_global_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET = None
BASE_PATH = None
num_m = num_l = num_d = total_nodes = None

_NODE_COUNTS = {
    1: (2166, 2657, 1304),
    2: (495, 240, 405),
}


def configure_dataset(dataset):
    """Configure paths and entity counts for one of the released datasets."""
    global DATASET, BASE_PATH, num_m, num_l, num_d, total_nodes
    if dataset not in _NODE_COUNTS:
        raise ValueError(f"dataset must be one of {sorted(_NODE_COUNTS)}")
    DATASET = dataset
    BASE_PATH = PROJECT_ROOT / f"dataset{dataset}"
    num_m, num_l, num_d = _NODE_COUNTS[dataset]
    total_nodes = num_m + num_l + num_d

##############################################################################################################
# 1. Data Loading and Graph Construction
##############################################################################################################

def load_data():
    """Load all similarity and association matrices from disk."""
    print("Loading data from disk...")

    # Dataset 1 includes row/column labels; Dataset 2 contains numeric tables.
    if DATASET == 2:
        csv_kwargs = {'header': None}
    else:
        csv_kwargs = {'index_col': 0}

    m_sim = pd.read_csv(BASE_PATH / "MiRNA_Similarity_Matrix.csv", **csv_kwargs).values
    l_sim = pd.read_csv(BASE_PATH / "LncRNA_Similarity_Matrix.csv", **csv_kwargs).values
    d_sim = pd.read_csv(BASE_PATH / "Disease_Similarity_Matrix.csv", **csv_kwargs).values

    adj_md = pd.read_csv(BASE_PATH / "Adj_MiRNA_Disease.csv", **csv_kwargs).values
    adj_ld = pd.read_csv(BASE_PATH / "Adj_LncRNA_Disease.csv", **csv_kwargs).values
    adj_lm = pd.read_csv(BASE_PATH / "Adj_LncRNA_MiRNA.csv", **csv_kwargs).values

    return m_sim, l_sim, d_sim, adj_md, adj_ld, adj_lm


def construct_knn_graph(sim_matrix, k=5):
    """Build symmetric k-NN graph from similarity matrix with self-loops."""
    np.fill_diagonal(sim_matrix, 0)
    row_idx = np.arange(sim_matrix.shape[0])[:, None]
    col_idx = np.argsort(sim_matrix, axis=1)[:, -k:]
    knn_matrix = np.zeros_like(sim_matrix)
    knn_matrix[row_idx, col_idx] = sim_matrix[row_idx, col_idx]
    knn_matrix = np.maximum(knn_matrix, knn_matrix.T)
    np.fill_diagonal(knn_matrix, 1.0)
    return knn_matrix


##############################################################################################################
# 2. Loss Function: Weighted BCE + KL Divergence + CRTC
##############################################################################################################

def D_losses(model, features, label_md, mask_md, label_ld, mask_ld, label_lm, mask_lm):
    """
    Multi-task joint loss with Cross-Relation Transitive Consistency (CRTC).

    Loss = L_md + L_ld + L_lm + λ_KL * L_KL + λ_CRTC * L_CRTC

    Each channel uses class-balanced weighted BCE. The CRTC term encourages
    the L-D predictions to be consistent with the transitive pseudo-labels
    derived from L-M and M-D predictions (ceRNA hypothesis).
    """
    predicted_adj_t, q_z_list, p_z_list = model(features)

    # 1. KL divergence (vMF posterior vs uniform hyperspherical prior)
    kl_divergence = 0
    for q_z, p_z in zip(q_z_list, p_z_list):
        kl_divergence += torch.distributions.kl.kl_divergence(q_z, p_z).mean()
    kl_divergence /= args.n

    # 2. Sigmoid mapping to probabilities
    predicted_adj_prob = torch.sigmoid(predicted_adj_t)

    # 3. Extract three bipartite sub-blocks
    off_m, off_l, off_d = 0, num_m, num_m + num_l
    pred_md = predicted_adj_prob[off_m:off_l, off_d:]       # (num_m, num_d)
    pred_ld = predicted_adj_prob[off_l:off_d, off_d:]       # (num_l, num_d)
    pred_lm = predicted_adj_prob[off_l:off_d, off_m:off_l]  # (num_l, num_m)

    def weighted_bce(pred, label, mask):
        """Class-balanced weighted binary cross-entropy loss."""
        pred_flat  = pred.reshape(-1)
        label_flat = label.reshape(-1)
        mask_flat  = mask.reshape(-1)
        bce_elem = F.binary_cross_entropy(
            pred_flat, label_flat, weight=mask_flat, reduction='none'
        )
        return bce_elem.mean()

    # 4. Per-channel reconstruction loss
    loss_md = weighted_bce(pred_md, label_md, mask_md)
    loss_ld = weighted_bce(pred_ld, label_ld, mask_ld)
    loss_lm = weighted_bce(pred_lm, label_lm, mask_lm)

    # 5. CRTC: Cross-Relation Transitive Consistency
    #    Pseudo-label T_ld = normalize(Â_lm × Â_md), based on ceRNA hypothesis:
    #    lncRNA --[sponges]--> miRNA --[regulates]--> Disease
    # Mask out MD/LM test positions so the pseudo-label is built only from
    # training-visible predictions (prevents cross-relation test-edge leakage).
    pred_lm_tr = pred_lm.detach() * (mask_lm > 0).float()
    pred_md_tr = pred_md.detach() * (mask_md > 0).float()
    T_ld_raw = torch.mm(pred_lm_tr, pred_md_tr)  # (num_l, num_d)
    T_ld = T_ld_raw / (T_ld_raw.sum(dim=1, keepdim=True) + 1e-8)  # Row-wise ℓ1 normalization

    # Only compute consistency on training positions (mask > 0)
    train_mask = (mask_ld > 0).float()
    diff = (pred_ld - T_ld) * train_mask
    loss_crtc = (diff ** 2).sum() / (train_mask.sum() + 1e-8)

    # 6. Total loss
    total_loss = (loss_md + loss_ld + loss_lm
                  + args.sample * kl_divergence
                  + args.lambda_crtc * loss_crtc)

    return total_loss, predicted_adj_prob


##############################################################################################################
# 3. Evaluation Metrics
##############################################################################################################

def get_metrics(real_score, predict_score):
    """Compute AUPR, AUC, F1, Accuracy, Recall, Specificity, Precision."""
    real_score = np.array(real_score).flatten()
    predict_score = np.array(predict_score).flatten()

    try:
        auc = roc_auc_score(real_score, predict_score)
        aupr = average_precision_score(real_score, predict_score)
    except ValueError:
        auc = 0.5
        aupr = 0.5

    sorted_predict_score = np.unique(predict_score)
    sorted_predict_score_num = len(sorted_predict_score)

    idx = (np.array([sorted_predict_score_num]) * np.arange(1, 1000) / 1000).astype(int)
    thresholds = sorted_predict_score[idx]
    thresholds = thresholds.reshape(-1, 1)

    predict_score_matrix = (predict_score >= thresholds).astype(int)

    TP = np.matmul(predict_score_matrix, real_score).flatten()
    FP = predict_score_matrix.sum(axis=1) - TP
    FN = real_score.sum() - TP
    TN = len(real_score) - TP - FP - FN

    f1_score_list = np.nan_to_num(2 * TP / (len(real_score) + TP - TN + 1e-8))
    accuracy_list = (TP + TN) / len(real_score)
    specificity_list = np.nan_to_num(TN / (TN + FP + 1e-8))
    recall_list = np.nan_to_num(TP / (TP + FN + 1e-8))
    precision_list = np.nan_to_num(TP / (TP + FP + 1e-8))

    max_index = np.argmax(f1_score_list)

    return [
        aupr, auc,
        f1_score_list[max_index],
        accuracy_list[max_index],
        recall_list[max_index],
        specificity_list[max_index],
        precision_list[max_index]
    ]


def evaluate_all_types(pred_adj_full, md_pos, md_neg, ld_pos, ld_neg, lm_pos, lm_neg):
    """Evaluate all three relation types and print metrics."""
    print("\n--- Evaluation Report ---")
    results = {}
    off_m, off_l, off_d = 0, num_m, num_m + num_l

    def eval_single_type(pos_idx, neg_idx, row_off, col_off, name):
        pos_rows, pos_cols = pos_idx[0] + row_off, pos_idx[1] + col_off
        neg_rows, neg_cols = neg_idx[0] + row_off, neg_idx[1] + col_off

        predict_pos = pred_adj_full[pos_rows, pos_cols]
        predict_neg = pred_adj_full[neg_rows, neg_cols]
        predict_score = np.concatenate([predict_neg, predict_pos])
        real_score = np.concatenate([np.zeros(len(predict_neg)), np.ones(len(predict_pos))])

        metrics = np.array(get_metrics(real_score.reshape(1, -1), predict_score.reshape(1, -1)))
        print(f"{name:<15} | AUC: {metrics[1]:.4f} AUPR: {metrics[0]:.4f} F1: {metrics[2]:.4f}")
        return metrics

    results['miRNA-Disease']  = eval_single_type(md_pos, md_neg, off_m, off_d, "miRNA-Disease")
    results['lncRNA-Disease'] = eval_single_type(ld_pos, ld_neg, off_l, off_d, "lncRNA-Disease")
    results['lncRNA-miRNA']   = eval_single_type(lm_pos, lm_neg, off_l, off_m, "lncRNA-miRNA")

    return results


##############################################################################################################
# 4. 5-Fold Cross-Validation
##############################################################################################################

def run_cross_validation():
    m_sim, l_sim, d_sim, adj_md, adj_ld, adj_lm = load_data()

    k_neighbors = 10
    m_knn = construct_knn_graph(m_sim.copy(), k=k_neighbors)
    l_knn = construct_knn_graph(l_sim.copy(), k=k_neighbors)
    d_knn = construct_knn_graph(d_sim.copy(), k=k_neighbors)

    all_fold_metrics = []
    ld_all_y_true = []
    ld_all_y_score = []
    output_csv = PROJECT_ROOT / f"final_multi_channel_results_dataset{DATASET}.csv"

    def sample_negatives(adj_matrix):
        """Sample 1:1 negative edges and shuffle in sync with positives."""
        pos = np.array(np.where(adj_matrix == 1))
        neg_all = np.array(np.where(adj_matrix == 0))
        num_pos = pos.shape[1]

        negative_rng = np.random.RandomState(args.split_seed)
        neg_indices = negative_rng.choice(neg_all.shape[1], num_pos, replace=False)
        neg = neg_all[:, neg_indices]

        shuffle_rng = np.random.RandomState(args.split_seed)
        shuffle_idx = shuffle_rng.permutation(num_pos)
        return pos[:, shuffle_idx], neg[:, shuffle_idx]

    # Sample positive/negative edges for all three relation types
    pos_md, neg_md = sample_negatives(adj_md)
    pos_ld, neg_ld = sample_negatives(adj_ld)
    pos_lm, neg_lm = sample_negatives(adj_lm)

    # ── Resource tracking ──────────────────────────────────────────────────────
    total_start_time = time.time()
    fold_times = []
    fold_mem_mbs = []
    param_count_reported = False  # Report parameter count once (fold 1 only)
    # ──────────────────────────────────────────────────────────────────────────

    for k in range(args.k_folds):
        set_global_seed(args.seed + k)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        fold_start_time = time.time()
        print(f"\n>>>>>> Fold {k+1}/{args.k_folds} Training <<<<<<")

        def get_fold_test_idx(arr, k):
            size = arr.shape[1] // args.k_folds
            if k != args.k_folds - 1:
                return tuple(arr[:, k*size:(k+1)*size])
            else:
                return tuple(arr[:, k*size:])

        # 1. Split current fold's test set
        md_test_pos, md_test_neg = get_fold_test_idx(pos_md, k), get_fold_test_idx(neg_md, k)
        ld_test_pos, ld_test_neg = get_fold_test_idx(pos_ld, k), get_fold_test_idx(neg_ld, k)
        lm_test_pos, lm_test_neg = get_fold_test_idx(pos_lm, k), get_fold_test_idx(neg_lm, k)

        # 2. Remove test positive edges from training topology
        tr_md, tr_ld, tr_lm = adj_md.copy(), adj_ld.copy(), adj_lm.copy()
        tr_md[md_test_pos] = 0
        tr_ld[ld_test_pos] = 0
        tr_lm[lm_test_pos] = 0

        # 3. Build adjacency dictionary for model
        adj_dict = {
            'mm': torch.FloatTensor(m_knn),
            'll': torch.FloatTensor(l_knn),
            'dd': torch.FloatTensor(d_knn),
            'md': torch.FloatTensor(tr_md),
            'ld': torch.FloatTensor(tr_ld),
            'lm': torch.FloatTensor(tr_lm),
        }

        # 4. Construct block-diagonal feature matrix X = diag(S_M, S_L, S_D)
        features_np = np.zeros((total_nodes, total_nodes), dtype=np.float32)
        features_np[0:num_m, 0:num_m] = m_sim
        features_np[num_m:num_m+num_l, num_m:num_m+num_l] = l_sim
        features_np[num_m+num_l:, num_m+num_l:] = d_sim
        features_tensor = torch.FloatTensor(features_np).to(device)

        # 5. Create class-balanced mask and label tensors
        def create_block_tensors(tr_adj, test_pos, test_neg):
            label_tensor = torch.FloatTensor(tr_adj).to(device)
            mask_np = np.ones_like(tr_adj, dtype=np.float32)

            # Zero-mask test positions (no gradient signal from test set)
            mask_np[test_pos] = 0.0
            mask_np[test_neg] = 0.0

            # Class-balanced positive weight: w+ = neg_count / pos_count
            num_zeros = (tr_adj == 0).sum()
            num_ones  = (tr_adj == 1).sum()
            local_pos_weight = float(num_zeros) / (num_ones + 1e-8)
            local_pos_weight = min(local_pos_weight, 800.0)  # Stability cap

            mask_np[tr_adj == 1] = local_pos_weight
            mask_tensor = torch.FloatTensor(mask_np).to(device)

            return label_tensor, mask_tensor

        label_md, mask_md = create_block_tensors(tr_md, md_test_pos, md_test_neg)
        label_ld, mask_ld = create_block_tensors(tr_ld, ld_test_pos, ld_test_neg)
        label_lm, mask_lm = create_block_tensors(tr_lm, lm_test_pos, lm_test_neg)

        # 6. Initialize model and optimizer
        args.input_dim = total_nodes  # Set input dim dynamically per dataset
        model = GraphMCHAN(adj_dict, device, num_m, num_l, num_d).to(device)
        optimizer = Adam(model.parameters(), lr=args.learning_rate)

        # ── Parameter count (reported once at Fold 1) ─────────────────────────
        if not param_count_reported:
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"\n=== Model Parameter Count (Dataset {DATASET}) ===")
            print(f"  Total parameters     : {total_params:,}")
            print(f"  Trainable parameters : {trainable_params:,}")
            print(f"  (approx. {total_params / 1e6:.2f} M)")
            param_count_reported = True
        # ──────────────────────────────────────────────────────────────────────

        # 7. Training loop
        model.train()
        for epoch in range(args.num_epoch):
            optimizer.zero_grad()
            loss, _ = D_losses(model, features_tensor,
                               label_md, mask_md,
                               label_ld, mask_ld,
                               label_lm, mask_lm)
            loss.backward()
            optimizer.step()

            if (epoch + 1) % 10 == 0:
                print(f"Fold {k+1} Epoch {epoch+1:03d} | Loss: {loss.item():.6f}")

        # 8. Deterministic evaluation (no sampling variance)
        model.eval()
        with torch.no_grad():
            pred_adj_full, _, _ = model.forward_deterministic(features_tensor)
            pred_adj_full = torch.sigmoid(pred_adj_full).cpu().numpy()
            
        off_l, off_d = num_m, num_m + num_l
        ld_pos_rows = ld_test_pos[0] + off_l
        ld_pos_cols = ld_test_pos[1] + off_d
        ld_neg_rows = ld_test_neg[0] + off_l
        ld_neg_cols = ld_test_neg[1] + off_d

        ld_score_pos = pred_adj_full[ld_pos_rows, ld_pos_cols]
        ld_score_neg = pred_adj_full[ld_neg_rows, ld_neg_cols]

        ld_all_y_score.append(np.concatenate([ld_score_neg, ld_score_pos]))
        ld_all_y_true.append(np.concatenate([np.zeros(len(ld_score_neg)),
                                            np.ones(len(ld_score_pos))]))

        fold_results = evaluate_all_types(
            pred_adj_full,
            md_test_pos, md_test_neg,
            ld_test_pos, ld_test_neg,
            lm_test_pos, lm_test_neg
        )

        for r_type, vals in fold_results.items():
            all_fold_metrics.append({
                'Fold': k + 1, 'Type': r_type,
                'AUPR': vals[0], 'AUC': vals[1], 'F1': vals[2],
                'Accuracy': vals[3], 'Recall': vals[4],
                'Specificity': vals[5], 'Precision': vals[6]
            })

        df_results = pd.DataFrame(all_fold_metrics)
        df_results.to_csv(output_csv, index=False)
        print(f"Fold {k+1} results saved to {output_csv}")

        # ── Per-fold resource stats ────────────────────────────────────────────
        fold_time = time.time() - fold_start_time
        peak_mem_mb = (
            torch.cuda.max_memory_allocated(device) / 1024 ** 2
            if device.type == "cuda"
            else 0.0
        )
        fold_times.append(fold_time)
        fold_mem_mbs.append(peak_mem_mb)
        print(f"Fold {k+1} | Time: {fold_time:.1f} s | Peak GPU Memory: {peak_mem_mb:.1f} MB")
        # ──────────────────────────────────────────────────────────────────────

        ld_y_true_all = np.concatenate(ld_all_y_true)
        ld_y_score_all = np.concatenate(ld_all_y_score)
        curve_file = PROJECT_ROOT / f"GraphMCHAN_LD_curve_dataset{DATASET}.npz"
        np.savez(curve_file, y_true=ld_y_true_all, y_score=ld_y_score_all)
        print(f"L-D curve data saved to {curve_file}")

    # ── 5-fold summary ────────────────────────────────────────────────────────
    total_time = time.time() - total_start_time
    avg_time = sum(fold_times) / len(fold_times)
    avg_mem  = sum(fold_mem_mbs) / len(fold_mem_mbs)
    max_mem  = max(fold_mem_mbs)
    print(f"\n=== Resource Summary (Dataset {DATASET}) ===")
    print(f"  Total 5-fold training time  : {total_time:.1f} s  ({total_time / 60:.1f} min)")
    print(f"  Average time per fold       : {avg_time:.1f} s")
    print(f"  Average peak GPU memory     : {avg_mem:.1f} MB  ({avg_mem / 1024:.2f} GB)")
    print(f"  Maximum peak GPU memory     : {max_mem:.1f} MB  ({max_mem / 1024:.2f} GB)")
    # ──────────────────────────────────────────────────────────────────────────


def parse_args():
    parser = argparse.ArgumentParser(description="Run GraphMCHAN five-fold cross-validation.")
    parser.add_argument(
        "--dataset",
        type=int,
        choices=sorted(_NODE_COUNTS),
        default=2,
        help="Released dataset to evaluate (default: 2).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    configure_dataset(cli_args.dataset)
    set_global_seed(args.seed)
    run_cross_validation()
