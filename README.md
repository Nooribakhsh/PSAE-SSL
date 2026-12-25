# PSAE-SSL — Parallel Stacked Autoencoder with Semi-Supervised Learning

MATLAB implementation of PSAE-SSL for community detection in social networks. The code follows the manuscript stage by stage; every experiment of the manuscript is a script in `experiments/`.

## Method overview

| Stage | Folder | Content |
|---|---|---|
| 1 | `src/stage1_node2vec/` | Node2Vec embeddings Z⁽⁰⁾ (biased random walks + Skip-gram with negative sampling, d = 128) |
| 2 | `src/stage2_psae/` | Parallel stacked autoencoder: B independent encoder–decoder branches, fusion layer, linear classifier. Community c is assigned to branch π(c) = ((c−1) mod B) + 1; during fine-tuning the supervised and separation gradients of a node reach only its branch. Pretraining with L_rec, then fine-tuning with L_rec + L_sup + L_sep (centroid-margin loss over labeled and pseudo-labeled nodes) and pseudo-label refresh every T = 5 epochs |
| 3 | `src/stage3_ahc/` | Sparse single-linkage agglomerative hierarchical clustering, dendrogram cut at maximum modularity (the number of communities is estimated), isolated nodes assigned to the nearest centroid, post-cut reassignment |
| — | `src/evaluation/` | NMI, ARI, ACC (Hungarian matching), modularity Q, latent-space separability (FDR, SC, DBI, CHI) |

## Repository structure

```
PSAE-SSL/
├── README.md
├── data/                          # edges.txt + labels.txt per dataset (see data/README.md)
│   └── karate, dolphins, football, polbooks, polblogs, email, cora, citeseer, pubmed, dblp
├── src/
│   ├── stage1_node2vec/
│   │   ├── node2vec.m                    # Stage 1 entry point
│   │   ├── node2vec_walk.m               # biased second-order random walk
│   │   ├── build_transition_probs.m      # walk transition probabilities (p, q)
│   │   ├── alias_setup.m, alias_draw.m   # alias sampling
│   │   └── train_skipgram.m              # Skip-gram with negative sampling
│   ├── stage2_psae/
│   │   ├── train_psae.m                  # Stage 2 entry point (pretraining + fine-tuning, full / mini-batch)
│   │   ├── psae_init.m                   # branches, fusion layer, classifier
│   │   ├── init_branch.m, init_he.m, init_lecun.m
│   │   ├── psae_forward.m, psae_backward.m      # forward pass / backprop with branch routing
│   │   ├── branch_forward.m, branch_backward.m
│   │   ├── branch_of_class.m             # community-to-branch map π(c)
│   │   ├── dense_forward.m, dense_backward.m
│   │   ├── relu.m, relu_grad.m, sigmoid.m, sigmoid_grad.m
│   │   ├── compute_losses.m              # L_rec, L_sup, L_sep, total loss
│   │   ├── separation_loss_and_grad.m    # centroid-margin separation loss
│   │   ├── generate_pseudo_labels.m      # pseudo-label generation and refresh
│   │   ├── build_class_idx_cell.m        # class sets of L ∪ P
│   │   ├── stratified_split.m            # training / validation split of the labeled nodes
│   │   └── adam_step.m, apply_adam_to_model.m, init_adam_moments.m
│   ├── stage3_ahc/
│   │   ├── ahc.m                         # sparse single-linkage AHC + maximum-modularity cut
│   │   ├── post_cut_reassignment.m       # affinity-based post-cut reassignment
│   │   ├── compute_modularity.m          # modularity Q
│   │   ├── simple_kmeans.m               # k-means (variant and controlled baseline)
│   │   └── find_root.m                   # union-find helper
│   ├── evaluation/
│   │   ├── evaluate_partition.m          # NMI, ARI, ACC, Q
│   │   ├── compute_nmi.m, compute_ari.m, compute_acc.m, hungarian_max.m
│   │   └── separability_metrics.m
│   └── utils/
│       ├── get_user_settings.m           # all adjustable settings
│       ├── get_dataset_config.m, get_training_budget.m, get_n2v_options.m
│       ├── psae_pipeline.m               # one full run: Stage 1 → 2 → 3 → metrics
│       ├── load_dataset.m, load_graph.m, load_labels.m, ensure_datasets.m, make_dblp_labels.m
│       ├── sample_labeled_set.m          # uniform sampling of the labeled nodes
│       ├── adjlist_to_edgelist.m, adjlist_to_sparse.m, adjlist_to_features.m
│       ├── friedman_test.m, wilcoxon_signed_rank.m, holm_adjust.m, avg_rank.m
│       └── get_results_dir.m, result_is_current.m, require_settings_confirmed.m, get_peak_mem_mb.m
└── experiments/                       # run order: README_ORDER.txt
    ├── everything.m                   # all experiments in order
    ├── all_datasets.m                 # main results
    ├── controlled_baselines.m         # Node2Vec + AHC, Node2Vec + k-means
    ├── ablation_all.m                 # PSAE-SSL and seven ablation variants
    ├── sensitivity_all.m              # runs the three sensitivity scripts below
    ├── sensitivity_branches_all.m     # number of branches B
    ├── retention_sensitivity.m        # pseudo-label retention rate ρ
    ├── sensitivity_label_all.m        # labeling ratio
    ├── separability_all.m             # latent-space separability
    ├── scalability_all.m, scalability_core.m, scal_worker.m   # time and memory
    ├── statistical_tests.m            # Friedman and Wilcoxon tests
    ├── make_tables.m                  # text tables from the saved results
    └── exp_run.m                      # shared runner (caching, seeds)
```

## Evaluation protocol

- Labeled nodes: ⌊0.1 N⌋ nodes drawn by uniform random sampling, one labeled set per dataset; about 15 % of them (at least one) are held out for early stopping and are excluded from L_sup, L_sep, the class centroids and the pseudo-label set.
- Ten independent runs per experiment (seeds 1–10 change the model initialization and Node2Vec, not the labeled set); the statistical tests use 30 runs.
- Metrics over all nodes: NMI, ARI, ACC, modularity Q (symmetrized adjacency matrix).
- The number of communities is not an input of PSAE-SSL: AHC cuts the dendrogram at the maximum-modularity level.
- Ablation variants: `-Node2Vec`, `SAE` (B = 1), `-sep`, `-SSL`, `k-means`, `-pseudo`, `-reassign`.

## Settings

All settings are in `src/utils/get_user_settings.m`: datasets, labeling ratio, optimizer and early stopping, epoch budgets, B, loss weights λ_rec / λ_sep / λ_sup, margin m, weight decay, Node2Vec parameters, pseudo-label interval T and retention rate ρ, reassignment constants δ and ε, per-dataset layer settings and batch sizes, and the sensitivity grids. When a setting that influences the results is changed, new results are written to `results_cfgXXXXXX/`, so runs with different settings never mix.

## Quick start

```matlab
cd experiments
addpath(genpath('../src'));
[adj, labels, K] = load_dataset('karate', '../data');
cfg = get_dataset_config('karate');
r = psae_pipeline(adj, labels, K, cfg, 1);   % r.NMI, r.ARI, r.ACC, r.Q, r.Khat

everything                                   % complete experiment pipeline
```

## Requirements

MATLAB R2019b or newer; no toolboxes are required.

## Datasets

Ten benchmark graphs (Karate, Dolphin, Football, Polbooks, Polblogs, Email, Cora, CiteSeer, PubMed, DBLP). Only the edges and the ground-truth community labels are used; node attributes are not. For DBLP the overlapping ground truth is converted into a single-label partition (each node → smallest community containing it, ties → lowest index) with `src/utils/make_dblp_labels.m`.
