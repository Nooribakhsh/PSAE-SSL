function grads = psae_backward(model, out, X, labels, labeledIdx, classIdxCellForSep, lambda, margin)
% PSAE_BACKWARD  Backprop of the total loss (Equation eq_tot).
%
%   Gradient routing (Section "Architecture"): a labeled node of community c
%   contributes to L_sup and L_sep, a pseudo-labeled node to L_sep only, and
%   in both cases the gradient reaches ONLY branch pi(c) (plus the fusion
%   layer and, for L_sup, the classifier), because the codes of the other
%   B-1 branches enter the fusion layer as constants. Nodes with neither a
%   label nor a pseudo-label contribute only to L_rec, which updates all
%   branches.
%
%   During pretraining call with lambda.sup = lambda.sep = 0, labeledIdx = []
%   and empty classIdxCellForSep.

N = out.N;
B = model.B;
K = model.numClasses;

% ---- dL/dXhat from L_rec (Equation eq_rec): Xhat is the mean of branch outputs ----
dXhat = lambda.rec * (2 / N) * (out.Xhat - X);
dXhat_b_common = dXhat / B;

% ---- dL/dHf from L_sup (Equation eq_sup) ----
dLogits = zeros(K, N);
if ~isempty(labeledIdx) && lambda.sup ~= 0
    nl = numel(labeledIdx);
    onehot = zeros(K, nl);
    onehot(sub2ind([K, nl], labels(labeledIdx), 1:nl)) = 1;
    p = out.probs(:, labeledIdx);
    dLogits(:, labeledIdx) = lambda.sup * (p - onehot) / nl;
end
dHf_sup = model.clf.W' * dLogits;
dW_clf  = dLogits * out.Hf';
db_clf  = sum(dLogits, 2);

% ---- dL/dHf from L_sep (Equation eq_sep) ----
dHf_sep = zeros(size(out.Hf));
if lambda.sep ~= 0
    [~, dHf_sep_raw] = separation_loss_and_grad(out.Hf, classIdxCellForSep, margin);
    dHf_sep = lambda.sep * dHf_sep_raw;
end
dHf = dHf_sup + dHf_sep;

% ---- fusion layer ----
[dW_fusion, db_fusion, dHcat] = dense_backward(dHf, out.fusionCache, model.fusion.W);

% ---- hard routing of the supervised / separation signal to branch pi(c) ----
nodeClass = zeros(1, N);
for k = 1:numel(classIdxCellForSep)
    nodeClass(classIdxCellForSep{k}) = k;
end
if ~isempty(labeledIdx)
    nodeClass(labeledIdx) = labels(labeledIdx);
end
route = branch_of_class(nodeClass, B);          % 1 x N, 0 = no branch

grads.branches = cell(B, 1);
rowStart = 1;
for b = 1:B
    latentDim = size(out.Hb_all{b}, 1);
    dHb_extra = dHcat(rowStart:rowStart + latentDim - 1, :) .* (route == b);
    rowStart = rowStart + latentDim;
    grads.branches{b} = branch_backward(model.branches{b}, out.branchCaches{b}, dXhat_b_common, dHb_extra);
end

grads.fusion = struct('dW', dW_fusion, 'db', db_fusion);
grads.clf    = struct('dW', dW_clf,    'db', db_clf);
end
