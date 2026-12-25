%% MAKE_TABLES_R4  Plain-text summaries of the saved results
%   1. main table (NMI, ARI, ACC, Q mean +- std over the ten runs)
%   2. ablation (mean of every metric per variant, averaged over datasets)
%   3. predicted number of communities before / after reassignment, relative
%      error, % moved nodes, % of moved nodes that are labeled
%   4. pseudo-label quality at the first / last refresh (purity on U and P,
%      accuracy of P, Jaccard overlap of consecutive retained sets)
clear; clc;
projectRoot = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(fullfile(projectRoot, 'src')));
resultsDir = get_results_dir(projectRoot);
usr = get_user_settings();
ds = usr.datasets;

fprintf('\n--- Main results (mean +- std, %d runs) ---\n%-10s %-16s %-16s %-16s %-16s\n', usr.numSeeds, 'dataset', 'NMI', 'ARI', 'ACC', 'Q');
for i = 1:numel(ds)
    f = fullfile(resultsDir, ['psae_ssl_' ds{i} '.mat']);
    if ~exist(f, 'file'), continue; end
    S = load(f);
    fprintf('%-10s', ds{i});
    for j = 1:4, fprintf(' %.4f+-%.4f ', S.meanScores(j), S.stdScores(j)); end
    fprintf('\n');
end

fprintf('\n--- Predicted number of communities and reassignment ---\n');
fprintf('%-10s %6s %14s %14s %9s %9s %9s\n', 'dataset', 'K', 'Khat before', 'Khat after', 'rel.err', '%moved', '%moved in L');
for i = 1:numel(ds)
    f = fullfile(resultsDir, ['psae_ssl_' ds{i} '.mat']);
    if ~exist(f, 'file'), continue; end
    S = load(f);
    fprintf('%-10s %6d %7.1f+-%-5.1f %7.1f+-%-5.1f %9.2f %9.1f %9.1f\n', ds{i}, S.trueK, ...
        mean(S.Kbefore), std(S.Kbefore), mean(S.Kafter), std(S.Kafter), ...
        abs(mean(S.Kafter) - S.trueK) / S.trueK, mean(S.nMoved), mean(S.nMovedLabeled));
end

fprintf('\n--- Pseudo-label quality (mean over runs) ---\n');
fprintf('%-10s | e=1: purU purP accP | last: purU purP accP | jaccard first last\n', 'dataset');
for i = 1:numel(ds)
    f = fullfile(resultsDir, ['psae_ssl_' ds{i} '.mat']);
    if ~exist(f, 'file'), continue; end
    S = load(f);
    a = nan(numel(S.pseudo), 7);
    for s = 1:numel(S.pseudo)
        P = S.pseudo{s};
        if isempty(P), continue; end
        a(s, :) = [P(1).purityU P(1).purityP P(1).accP P(end).purityU P(end).purityP P(end).accP NaN];
        if numel(P) >= 3, a(s, 7) = P(end).jaccard; end
    end
    jf = nan(numel(S.pseudo), 1);
    for s = 1:numel(S.pseudo)
        P = S.pseudo{s}; if numel(P) >= 2, jf(s) = P(2).jaccard; end
    end
    m = mean(a, 1, 'omitnan');
    fprintf('%-10s | %.3f %.3f %.3f | %.3f %.3f %.3f | %.3f %.3f\n', ds{i}, m(1:6), mean(jf, 'omitnan'), m(7));
end
