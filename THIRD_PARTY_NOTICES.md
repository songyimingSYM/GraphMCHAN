# Third-party notices

## `hyperspherical_vae`

Files covered:

- `hyperspherical_vae/__init__.py`
- `hyperspherical_vae/ops/__init__.py`
- `hyperspherical_vae/ops/ive.py`
- `hyperspherical_vae/distributions/__init__.py`
- `hyperspherical_vae/distributions/hyperspherical_uniform.py`
- `hyperspherical_vae/distributions/von_mises_fisher.py`

These files were copied unchanged from the HKANLP code release:

- W. Zhang, W. Fan, W. Su, and N. Bouguila, "HKANLP: Link Prediction With
  Hyperspherical Embeddings and Kolmogorov-Arnold Networks," *IEEE Transactions
  on Neural Networks and Learning Systems*, 37(2):966--980, 2026.
  <https://doi.org/10.1109/TNNLS.2025.3614341>
- Code: <https://github.com/zxj8806/HKANLP>
- HKANLP commit used for comparison:
  `89a2c4e855037dbff53c0d8a1e3f2f0903e534fd`

The HKANLP package derives from the upstream S-VAE PyTorch implementation:

- T. R. Davidson, L. Falorsi, N. De Cao, T. Kipf, and J. M. Tomczak,
  "Hyperspherical Variational Auto-Encoders," UAI 2018.
  <https://arxiv.org/abs/1804.00891>
- Code: <https://github.com/nicola-decao/s-vae-pytorch>
- Upstream commit used for comparison:
  `671c46c0772a2c92a602252311864c48c816bc44`

Relative to that upstream commit, the HKANLP copy changes one default argument
in `distributions/hyperspherical_uniform.py`: `validate_args=None` becomes
`validate_args=False`. The other bundled source files are identical. GraphMCHAN
inherits that one-line HKANLP change and makes no additional changes to these
third-party source files.

The upstream package is distributed under the MIT License. Its license text and
copyright notice are reproduced in `hyperspherical_vae/LICENSE`, as required by
that license. GraphMCHAN's use of this package does not imply authorship of the
third-party implementation.
