# Model architecture
hidden1_dim = 32        # First MCHA Layer output dimension
hidden2_dim = 32        # Second MCHA Layer output / latent space dimension
num_heads = 2           # Number of attention heads in MCHA Layer

# vMF variational encoder
n = 7                   # Number of parallel encoder branches (n_s in the paper)
sample = 0.1            # Perturbation magnitude and KL coefficient (λ)

# CRTC: Cross-Relation Transitive Consistency
lambda_crtc = 0.1       # CRTC regularization coefficient

# Training
num_epoch = 180
learning_rate = 0.0015
k_folds = 5
seed = 42               # Model seed; fold k uses seed + k
split_seed = 0          # Negative sampling and fold-order seed
