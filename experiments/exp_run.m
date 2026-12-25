function S = exp_run(name, variant, outFile, extra)
% EXP_RUN  Run one PSAE-SSL variant on one dataset for usr.numSeeds seeds and
%   cache the result in outFile (resumable; recomputed if numSeeds changed).
%
%   S = EXP_RUN(name, variant, outFile, extra)
%     extra : struct of additional psae_pipeline options (B, labelFrac,
%             numLabeled, rho, ...)
%
%   Protocol: one labeled split per dataset (labelSeed = 1), the seeds only
%   change the model initialization (and Node2Vec). Node2Vec embeddings are
%   cached on disk and shared by all variants that use them, so every variant
%   starts from the same Z^(0) as the full model for the same seed.
%
%   S.scores  numSeeds x 4  [NMI ARI ACC Q]
%   S.Kbefore, S.Kafter, S.nMoved, S.nMovedLabeled, S.trainTime, S.inferTime
%   S.pseudo  cell (one entry per seed): pseudo-label log of the run

if nargin < 4, extra = struct(); end
projectRoot = fileparts(fileparts(mfilename('fullpath')));
usr = get_user_settings();
numSeeds = usr.numSeeds;
if result_is_current(outFile, numSeeds)
    S = load(outFile);
    return
end
resultsDir = fileparts(outFile);
z0Dir = fullfile(resultsDir, 'z0cache');
if ~exist(z0Dir, 'dir'), mkdir(z0Dir); end

cfg = get_dataset_config(name);
[adjList, allLabels, K] = load_dataset(name, fullfile(projectRoot, 'data'));
n = numel(adjList);

metricNames = {'NMI', 'ARI', 'ACC', 'Q'};
scores = nan(numSeeds, 4);
Kbefore = nan(numSeeds, 1); Kafter = Kbefore; nMoved = Kbefore; nMovedLabeled = Kbefore;
trainTime = Kbefore; inferTime = Kbefore;
pseudo = cell(numSeeds, 1);
sepBefore = nan(numSeeds, 4); sepAfter = nan(numSeeds, 4);
errors = cell(numSeeds, 1);
for s = 1:numSeeds
    try
        opts = extra;
        opts.variant = variant;
        opts.labelSeed = 1;
        opts.logPseudo = true;
        if ~strcmp(variant, '-Node2Vec')
            zf = fullfile(z0Dir, sprintf('%s_s%d.mat', name, s));
            if exist(zf, 'file')
                Zs = load(zf, 'Z0'); Z0 = Zs.Z0;
            else
                Z0 = node2vec(adjList, get_n2v_options(cfg, n, s));
                save(zf, 'Z0', '-v7');
            end
            opts.Z0 = Z0;
        end
        r = psae_pipeline(adjList, allLabels, K, cfg, s, opts);
        scores(s, :) = [r.NMI, r.ARI, r.ACC, r.Q];
        Kbefore(s) = r.Kbefore; Kafter(s) = r.Kafter;
        nMoved(s) = 100 * r.nMoved / n;
        nMovedLabeled(s) = 100 * r.nMovedLabeled / max(r.nMoved, 1);
        trainTime(s) = r.trainTime; inferTime(s) = r.inferTime;
        pseudo{s} = r.pseudo;
        if isfield(r, 'sepAfter')
            sepBefore(s, :) = [r.sepBefore.FDR r.sepBefore.SC r.sepBefore.DBI r.sepBefore.CHI];
            sepAfter(s, :)  = [r.sepAfter.FDR r.sepAfter.SC r.sepAfter.DBI r.sepAfter.CHI];
        end
    catch ME
        errors{s} = ME.message;
        warning('[%s|%s] seed %d failed: %s', name, variant, s, ME.message);
    end
end
ok = all(~isnan(scores), 2);
meanScores = mean(scores(ok, :), 1);
stdScores = std(scores(ok, :), 0, 1);
matlabVersion = version; %#ok<NASGU>
S = struct('name', name, 'variant', variant, 'metricNames', {metricNames}, 'scores', scores, ...
    'meanScores', meanScores, 'stdScores', stdScores, 'Kbefore', Kbefore, 'Kafter', Kafter, ...
    'nMoved', nMoved, 'nMovedLabeled', nMovedLabeled, 'trainTime', trainTime, ...
    'inferTime', inferTime, 'sepBefore', sepBefore, 'sepAfter', sepAfter, 'pseudo', {pseudo}, 'errors', {errors}, 'trueK', K, ...
    'numSeeds', numSeeds, 'extra', extra);
save(outFile, '-struct', 'S');
end
