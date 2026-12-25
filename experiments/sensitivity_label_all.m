%% Sensitivity to the labeling ratio {1,5,10,20,30,50}% (NMI, 10 runs)
% One labeled set per ratio, drawn by uniform sampling with floor(ratio*N)
% nodes; the runs vary only the model initialization. Karate: 1% is infeasible
% (N/A); at 5% two labeled nodes are used (one per community for K = 2).
% Baselines (DSSC, CDMEC, AECD-PSO, SelfGAE) are not part of this package.
clear; clc; close all;
projectRoot = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(fullfile(projectRoot, 'src')));
resultsDir = get_results_dir(projectRoot);
usr = get_user_settings();
require_settings_confirmed();
ratios = usr.labelRatios;
for di = 1:numel(usr.labelSensDatasets)
    name = usr.labelSensDatasets{di};
    for ri = 1:numel(ratios)
        extra = struct('labelFrac', ratios(ri));
        if strcmp(name, 'karate')
            if abs(ratios(ri) - 0.01) < 1e-9, continue; end            % N/A
            if abs(ratios(ri) - 0.05) < 1e-9, extra.numLabeled = 2; end
        end
        S = exp_run(name, 'full', fullfile(resultsDir, sprintf('labelratio_%s_%03d.mat', name, round(100 * ratios(ri)))), extra);
        fprintf('[%s] ratio=%.2f  NMI %.4f +- %.4f\n', name, ratios(ri), S.meanScores(1), S.stdScores(1));
    end
end
