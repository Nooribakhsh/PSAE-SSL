Execution order (MATLAB R2019b or newer, base MATLAB only)

  everything                     % runs all steps below in order

  1. all_datasets                % NMI, ARI, ACC, Q; predicted number of communities,
                                 % reassignment statistics, pseudo-label quality logs
  2. controlled_baselines        % Node2Vec + AHC, Node2Vec + k-means
  3. ablation_all                % PSAE-SSL and its seven variants (+ separability)
  4. sensitivity_all             % branches B = 1..5, retention rate rho, labeling ratio
  5. separability_all            % latent-space separability before / after PSAE-SSL
  6. scalability_all             % training time, inference time, peak memory
  7. statistical_tests           % Friedman and Wilcoxon tests (30 runs per method and dataset)
  8. make_tables                 % text tables from the saved results

Notes
- All settings are in src/utils/get_user_settings.m.
- One labeled split per dataset (labelSeed = 1); the ten seeds change only the model
  initialization. The number of labeled nodes is floor(0.1 N).
- The comparison methods are not part of this package. statistical_tests reads their
  per-run scores from results/baseline_runs.mat.
- Every step is resumable; results are written to results/.
