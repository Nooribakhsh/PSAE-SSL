%% STATISTICAL_TESTS  Friedman and Wilcoxon tests on NMI, ARI, ACC, Q
%   Protocol of the manuscript: 30 independent runs of EVERY method on EVERY
%   dataset (separate from the ten runs of the main tables). In each run the
%   methods are ranked on every dataset (rank 1 = best); the ranks are averaged
%   over the 30 runs; the Friedman statistic is computed from the average
%   ranks over the N datasets on which all k methods ran (DBLP is excluded
%   when DSSC could not run: NaN). Wilcoxon signed-rank: PSAE-SSL (control)
%   versus every other method, paired over the 30 runs of each dataset,
%   Holm-corrected over the comparisons of a dataset.
%
%   PSAE-SSL runs are computed here (cached in results/stat_runs/). The
%   baselines are NOT part of this package: provide their per-run scores in
%       results/baseline_runs.mat
%         runs        [30 x 10 datasets x nBase x 4 metrics]  (NaN = N/A)
%         methodNames {1 x nBase}
%       dataset order: usr.statDatasets ; metric order: NMI, ARI, ACC, Q
clear; clc;
projectRoot = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(fullfile(projectRoot, 'src')));
resultsDir = get_results_dir(projectRoot);
usr = get_user_settings();
require_settings_confirmed();
datasets = usr.statDatasets;
nRuns = usr.statSeeds;
metricNames = {'NMI', 'ARI', 'ACC', 'Q'};
runDir = fullfile(resultsDir, 'stat_runs');
if ~exist(runDir, 'dir'), mkdir(runDir); end

%% 1. 30 PSAE-SSL runs per dataset
psae = nan(nRuns, numel(datasets), 4);
for di = 1:numel(datasets)
    name = datasets{di};
    f = fullfile(runDir, [name '.mat']);
    if exist(f, 'file')
        S = load(f);
        if size(S.sc, 1) >= nRuns, psae(:, di, :) = reshape(S.sc(1:nRuns, :), nRuns, 1, 4); continue; end
    end
    cfg = get_dataset_config(name);
    [adjList, allLabels, K] = load_dataset(name, fullfile(projectRoot, 'data'));
    sc = nan(nRuns, 4);
    for s = 1:nRuns
        r = psae_pipeline(adjList, allLabels, K, cfg, s, struct('labelSeed', 1, 'verbose', false));
        sc(s, :) = [r.NMI r.ARI r.ACC r.Q];
    end
    save(f, 'sc');
    psae(:, di, :) = reshape(sc, nRuns, 1, 4);
end

%% 2. baselines
bf = fullfile(resultsDir, 'baseline_runs.mat');
if ~exist(bf, 'file')
    fprintf(['PSAE-SSL runs are cached. Provide %s (runs, methodNames) to run the\n' ...
             'Friedman / Wilcoxon tests against the baselines.\n'], bf);
    return
end
B = load(bf);
methods = [{'PSAE-SSL'}, B.methodNames(:)'];
k = numel(methods);
runs = cat(3, reshape(psae, nRuns, numel(datasets), 1, 4), B.runs);      % runs x ds x k x metric

out = struct();
for mi = 1:4
    ranks = nan(numel(datasets), k);
    for di = 1:numel(datasets)
        X = squeeze(runs(:, di, :, mi));                  % runs x k
        if any(isnan(X(:))), continue; end                 % method missing on this dataset
        rr = zeros(nRuns, k);
        for t = 1:nRuns
            rr(t, :) = avg_rank(-X(t, :));                 % rank 1 = best (higher is better)
        end
        ranks(di, :) = mean(rr, 1);
    end
    used = all(~isnan(ranks), 2);
    Rm = ranks(used, :); N = size(Rm, 1);
    Rj = mean(Rm, 1);
    chi2 = 12 * N / (k * (k + 1)) * (sum(Rj .^ 2) - k * (k + 1) ^ 2 / 4);
    p = gammainc(chi2 / 2, (k - 1) / 2, 'upper');
    W = chi2 / (N * (k - 1));
    fprintf('\n%s: N=%d datasets, k=%d methods, chi2=%.3f, p=%.3g, Kendall W=%.3f\n', metricNames{mi}, N, k, chi2, p, W);
    for j = 1:k, fprintf('   %-10s avg rank %.2f\n', methods{j}, Rj(j)); end
    % Wilcoxon: PSAE-SSL vs each baseline, per dataset, Holm over the k-1 comparisons
    pw = nan(numel(datasets), k - 1);
    for di = 1:numel(datasets)
        X = squeeze(runs(:, di, :, mi));
        pr = nan(1, k - 1);
        for j = 2:k
            if any(isnan(X(:, j))), continue; end
            res = wilcoxon_signed_rank(X(:, 1), X(:, j));
            pr(j - 1) = res.p;
        end
        pw(di, :) = holm_adjust(pr);
    end
    out.(metricNames{mi}) = struct('ranks', ranks, 'avgRank', Rj, 'chi2', chi2, 'p', p, 'W', W, 'wilcoxonHolm', pw);
end
save(fullfile(resultsDir, 'statistical_tests.mat'), 'out', 'methods', 'datasets', 'metricNames');
