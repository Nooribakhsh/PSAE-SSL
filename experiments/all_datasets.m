%% Main PSAE-SSL results on all datasets: NMI, ARI, ACC, Q (10 runs each)
% Output: results/psae_ssl_<dataset>.mat  (resumable)
%   also holds the predicted number of communities before/after the post-cut
%   reassignment, the share of reassigned nodes (Table K) and the
%   pseudo-label quality logs (Table pseudo-label purity / accuracy / overlap).
clear; clc; close all;
projectRoot = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(fullfile(projectRoot, 'src')));
resultsDir = get_results_dir(projectRoot);
usr = get_user_settings();
require_settings_confirmed();
ensure_datasets(projectRoot, usr.datasets, usr);
for di = 1:numel(usr.datasets)
    name = usr.datasets{di};
    fprintf('\n=== %s ===\n', name);
    S = exp_run(name, 'full', fullfile(resultsDir, ['psae_ssl_' name '.mat']));
    fprintf('[%s] NMI %.4f  ARI %.4f  ACC %.4f  Q %.4f\n', name, S.meanScores);
end
