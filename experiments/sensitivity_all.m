%% sensitivity_all
% Runs all sensitivity experiments sequentially:
%   1) number of branches B = 1..5          (sensitivity_branches_all)
%   2) pseudo-label retention rate rho      (retention_sensitivity)
%   3) labeling ratio 1% ... 50%            (sensitivity_label_all)
clear; clc; close all;
sensitivity_branches_all;
retention_sensitivity;
sensitivity_label_all;
