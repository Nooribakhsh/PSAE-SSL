function acc = compute_acc(trueLabels, predLabels)
% COMPUTE_ACC  Clustering accuracy (Equation eq_ACC of the manuscript):
%   fraction of nodes assigned to the correct community under the best
%   ONE-TO-ONE matching between predicted clusters and ground-truth
%   communities (Hungarian algorithm). When the numbers of clusters differ,
%   only min(#clusters, #classes) pairs can be matched and the nodes of the
%   unmatched clusters (or classes) are counted as errors.

trueLabels = trueLabels(:);
predLabels = predLabels(:);
n = numel(trueLabels);
[~, ~, iy] = unique(trueLabels);
[~, ~, ic] = unique(predLabels);
cont = accumarray([ic, iy], 1, [], [], 0, true);    % rows: clusters, cols: classes
assignment = hungarian_max(cont);
matched = 0;
for r = 1:numel(assignment)
    if assignment(r) > 0
        matched = matched + full(cont(r, assignment(r)));
    end
end
acc = matched / n;
end
