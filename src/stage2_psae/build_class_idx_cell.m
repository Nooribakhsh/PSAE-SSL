function classIdxCell = build_class_idx_cell(trainIdx, trainLabels, P_idx, P_label, K)
% BUILD_CLASS_IDX_CELL  classIdxCell{k} = (L_train u P) restricted to class
%   k: the node set whose fused embeddings define the centroid mu_k of
%   Equation eq_sep (equal unit weight for labeled and pseudo-labeled nodes).
classIdxCell = cell(1, K);
trainIdx = trainIdx(:)'; trainLabels = trainLabels(:)';
P_idx = P_idx(:)'; P_label = P_label(:)';
allIdx = [trainIdx, P_idx];
allLab = [trainLabels, P_label];
[sl, ord] = sort(allLab);
si = allIdx(ord);
bounds = [0, find(diff(sl) ~= 0), numel(sl)];
for t = 1:numel(bounds) - 1
    seg = bounds(t) + 1:bounds(t + 1);
    if isempty(seg), continue; end
    classIdxCell{sl(seg(1))} = unique(si(seg));
end
end
