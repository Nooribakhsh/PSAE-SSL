%% Sensitivity to the pseudo-label retention rate rho (NMI, 10 runs)
% rho = 0 is the -pseudo variant, rho = 0.20 is PSAE-SSL.
clear; clc; close all;
projectRoot = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(fullfile(projectRoot, 'src')));
resultsDir = get_results_dir(projectRoot);
usr = get_user_settings();
require_settings_confirmed();
vals = usr.retentionValues;
for di = 1:numel(usr.retentionDatasets)
    name = usr.retentionDatasets{di};
    for ri = 1:numel(vals)
        S = exp_run(name, 'full', fullfile(resultsDir, sprintf('retention_%s_rho%03d.mat', name, round(100 * vals(ri)))), ...
            struct('rho', vals(ri)));
        fprintf('[%s] rho=%.2f  NMI %.4f +- %.4f\n', name, vals(ri), S.meanScores(1), S.stdScores(1));
    end
end
