# GraphMCHAN

GraphMCHAN is a relation-aware hyperspherical graph autoencoder for joint
prediction of miRNA--disease, lncRNA--disease, and lncRNA--miRNA associations.
This repository contains the implementation used for the manuscript
"GraphMCHAN: Relation-Aware Hyperspherical Graph Autoencoder for Joint
ncRNA-Disease Association Prediction."

## Repository contents

- `5kfold.py`: deterministic five-fold cross-validation and evaluation.
- `model.py`: MCHA encoder, hyperspherical variational representation, and
  relation-aware expert-routing decoder.
- `args.py`: reported model and training hyperparameters.
- `dataset1/` and `dataset2/`: association and similarity matrices used in the
  experiments.
- `hyperspherical_vae/`: unchanged third-party vMF distribution code; see
  `THIRD_PARTY_NOTICES.md` and `hyperspherical_vae/LICENSE`.

## Environment

The checked environment used Python 3.12.3 with the exact package versions in
`requirements.txt`. Create an isolated environment and install the dependencies:

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
~~~

The checked GPU build was PyTorch 2.8.0 with CUDA 12.8 and cuDNN 9.1. For a GPU
installation, select the PyTorch wheel compatible with the local CUDA driver.
The code also runs on CPU, although training Dataset 1 is computationally
expensive.

## Reproduction

Run Dataset 2 (the default):

~~~bash
python 5kfold.py
~~~

Run Dataset 1:

~~~bash
python 5kfold.py --dataset 1
~~~

Outputs are written beside the script as
`final_multi_channel_results_dataset<id>_n7.csv` and
`GraphMCHAN_LD_curve_dataset<id>_n7.npz`.

The released configuration uses five folds, model seed 42 (incremented by fold),
negative-sampling seed 0, seven encoder branches, 180 epochs, and deterministic
PyTorch algorithms. Exact floating-point equality across different operating
systems, GPU models, CUDA versions, or PyTorch builds is not guaranteed.

## Data provenance

The matrices are the two processed datasets described in the manuscript. The
association data originate from the Molecular Association Network (MAN) described
by Guo et al. in *Molecular Therapy--Nucleic Acids*, volume 19, pages 498--506
(published online in 2019; issue year 2020):
<https://doi.org/10.1016/j.omtn.2019.10.046>. The underlying sources are HMDD
v3.0, LncRNADisease 2.0, and lncRNASNP2. RNA similarities are cosine similarities
of 3-mer frequency vectors; disease similarities follow the MeSH-DAG method of
Wang et al. (2010).

Before publishing the bundled matrices, the authors should confirm redistribution
permission and comply with the terms and attribution requirements of MAN and all
underlying databases. Public availability alone is not necessarily a
redistribution license.

## Third-party code and citation

The bundled `hyperspherical_vae` package was copied unchanged from the HKANLP
code release. HKANLP derives this package from the MIT-licensed
`nicola-decao/s-vae-pytorch` implementation and carries one documented
one-line change. Full provenance, license information, and suggested citations
are in `THIRD_PARTY_NOTICES.md`.

No license is asserted here for the original GraphMCHAN files; the authors should
add the journal- and institution-approved repository license before public release.
