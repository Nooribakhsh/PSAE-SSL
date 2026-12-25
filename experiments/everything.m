%% everything  Master script: the complete experiment order for main_R4.
% All settings: src/utils/get_user_settings.m. Every step is resumable.
% DBLP is large (long run time, high memory; the O(n^2) post-cut
% reassignment dominates).
clear; clc; close all;
setappdata(0, 'psae_t0', tic);
steps = {'all_datasets', 'controlled_baselines', 'ablation_all', 'sensitivity_all', ...
         'separability_all', 'scalability_all', 'statistical_tests', 'make_tables'};
for i = 1:numel(steps)
    fprintf('\n>>> [%d/%d] %s\n', i, numel(steps), steps{i});
    run(steps{i});
    setappdata(0, 'psae_steps_done', i);
end
fprintf('\nALL FINISHED in %.1f minutes\n', toc(getappdata(0, 'psae_t0')) / 60);
