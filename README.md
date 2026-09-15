# METrIC-G
This repository contains the code accompanying the paper
“METrIC-G: Multigraph Enrichment and Time-Aware Message Passing for Imbalanced Classification in Transaction Graphs”, accepted at CIKM 2026.


## Summary
In this repository, you can find the code to train and evaluate METrIC-G, a novel graph neural network mechanism that performs temporal features extraction, rule-based graph enrichment and incorporates temporal dynamics into message passing. METrIC-G prioritizes more recent transactions when aggregating node messages (leveraging exponential decay), enabling better detection of time-sensitive patterns.

<!-- ## Code repository

The official GitHub repository for this project is:
- https://github.com/D-Stiv/METrIC_G -->

## Tool Version
This repository corresponds to:

- METrIC_G v1.0.0 (initial research release accompanying the CIKM publication)

Future updates or experimental extensions should be versioned separately.

Operating System: Any 64-bit OS supporting Python and PyTorch (e.g., Linux, macOS, Windows)
- Python: 3.8.10
- PyTorch: 2.2.2
- NumPy: 1.21.0
- Architecture: 64-bit machine
- Containerization: No container (e.g., Docker) is required. The code runs in a standard Python virtual environment.
GPU support is optional but recommended for faster training.

## Setup

- Create a new virtual environment, and activate.
```bash
virtualenv venv
source venv/bin/activate
```

- Install Pytorch and Pytorch Geometric
```bash
pip install torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2
pip install torch-geometric
pip install -r requirements.txt
```

## Data

### Data Format

The minimal required features for transaction data are:
- *transaction_id*: unique identifier of a transaction
- *source*: the source entity of the transaction
- *target*: the target entity of the transaction
- *timestamp*: the timestamp of the transaction
- *src_label*: the label of the source entity (fraudulent or not) [for node classification tasks]
- *tgt_label*: the label of the target entity (fraudulent or not) [for node classification tasks]
- *edge_label*: the label of the transaction (fraudulent or not) [for edge classification tasks]
- *features*: a set of quantitative features associated with the transaction (e.g., amount, type, quantity, etc.)


## Run the Code
```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 && python3 main.py --data dataset_name --model pna --emlps --reverse_mp --ego --flatten_edges --edge_agg_type pna --n_epochs 200 --patience 50 --temporal_mp 1 --seed 42 --tem_feat_class "['TAEC', 'TAC', 'TRM']" --class_weight "[1,5]" --treedepth 8 --median_threshold 1
```

<!-- ## Affiliations
- Data Science and Intelligent Systems Group (DSIS), University of Bonn, Bonn. Germany
- Lamarr Institute for Machine Learning and Artificial Intelligence, Bonn. Germany
- Leibniz Universität Hannover, L3S Research Center, Hannover, Germany -->


## Acknowledgements
This work was partially funded by the Federal Ministry of Research, Technology and Space of Germany (BMFTR), Germany (ATTENTION!, 01MJ22012C and 01MJ22012D), the Federal Ministry for Transport (BMV), Germany (MoToRes, 01F2271A and 01F2271C), and the Lamarr Institute for Machine Learning and Artificial Intelligence, Bonn. Germany.

## Citation

if you find this work relevant, please cite us:

```bibtex
@inporceedings{gounoue2026metricg,
  title = {METrIC-G: Multigraph Enrichment and Time-Aware Message Passing for Imbalanced Classification in Transaction Graphs},
  author = {Gounoue, Steve and Markwald, Marco and Sao, Ashutosh and Gottschalk, Simon and Demidova, Elena},
  year = {2026},
  booktitle = {Proceedings of the 35th ACM International Conference on Information and Knowledge Management, {CIKM}},
  doi = {https://doi.org/10.1145/3799682.3840671}
}
```


## License

This repository contains code under **multiple licenses**.

### MIT License
All original code written by the author of this repository is
licensed under the MIT License (see `LICENSE`).

We extend PNAConv (PyG) with a temporal message reweighting mechanism based on exponential decay (TemporalPNAConv in ```pna.py```). As a derivative works of **PyTorch Geometric**, it remains Licensed under the MIT License.

### Apache License 2.0

The following files are derivative works from ```MEGA-GNN``` (Multigraph Message Passing with Bi-Directional Multi-Edge Aggregations, Bilgi et al.) and remain under
Apache 2.0:
- ``load_data.py``: we integrated temporal feature extraction and symbolic rule generation (temporal_feature_extraction, detect_outliers, extract_outliers, compute_rule_vectors, create_dgl_graph, create_symbolic_rules, substitute_features)
- ``models.py``: we incorporated timestamp information into edge features for temporal message passing.
- ``train_utils``.py: we computed new metrics for model evaluation
- ``training_node.py``: we inserted a mechanism to monito the best model based on validation perfprmance
- ``training_edge``.py: we inserted a mechanism to monito the best model based on validation perfprmance

The content of ``data_util.py`` is taken from ```MEGA-GNN```. We selected relevant modules and did not insert any own content. They remain licensed under Apache 2.0


The modifications are indicated in the header of each file.

See `LICENSE-APACHE` and `NOTICE` for details.
