%% Controlled baselines: PSAE replaced by the identity mapping on Z^(0)
%   N2V+AHC    : Stage 3 (modularity cut + reassignment) directly on Node2Vec
%   N2V+kmeans : k-means with the true K on Node2Vec
% Same ten seeds (and the same cached Node2Vec embeddings) as PSAE-SSL.
clear; clc; close all;
projectRoot = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(fullfile(projectRoot, 'src')));
resultsDir = get_results_dir(projectRoot);
usr = get_user_settings();
require_settings_confirmed();
ensure_datasets(projectRoot, usr.datasets, usr);
variants = {'N2V+AHC', 'N2V+kmeans'}; tags = {'n2vahc', 'n2vkmeans'};
for di = 1:numel(usr.datasets)
    for vi = 1:2
        name = usr.datasets{di};
        S = exp_run(name, variants{vi}, fullfile(resultsDir, ['controlled_' name '_' tags{vi} '.mat']));
        fprintf('[%s|%s] NMI %.4f ARI %.4f ACC %.4f Q %.4f\n', name, variants{vi}, S.meanScores);
    end
end
