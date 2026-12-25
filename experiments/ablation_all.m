%% Ablation study: PSAE-SSL and its seven variants, 10 runs each
% -Node2Vec, SAE (B=1), -sep, -SSL, k-means (true K), -pseudo, -reassign.
% Output: results/ablation_<dataset>_<tag>.mat (resumable).
clear; clc; close all;
projectRoot = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(fullfile(projectRoot, 'src')));
resultsDir = get_results_dir(projectRoot);
usr = get_user_settings();
require_settings_confirmed();
ensure_datasets(projectRoot, usr.datasets, usr);
variants = {'full','-Node2Vec','SAE','-sep','-SSL','k-means','-pseudo','-reassign'};
tags     = {'full','noN2V','SAE','nosep','noSSL','kmeans','nopseudo','noreassign'};
for di = 1:numel(usr.datasets)
    name = usr.datasets{di};
    for vi = 1:numel(variants)
        fprintf('\n=== %s | %s ===\n', name, variants{vi});
        extra = struct('computeSep', true);
        if strcmp(variants{vi}, 'full')
            f = fullfile(resultsDir, ['psae_ssl_' name '.mat']);   % identical to the main run
            if exist(f, 'file') && result_is_current(f, usr.numSeeds)
                continue
            end
        end
        S = exp_run(name, variants{vi}, fullfile(resultsDir, ['ablation_' name '_' tags{vi} '.mat']), extra);
        fprintf('[%s|%s] NMI %.4f ARI %.4f ACC %.4f Q %.4f\n', name, variants{vi}, S.meanScores);
    end
end
