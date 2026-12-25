function [labels, info] = post_cut_reassignment(Hf, labels, delta, epsAff, labeledMask)
% POST_CUT_REASSIGNMENT  Post-cut reassignment (Equation eq_assign).
%
%   Every node i is re-scored against every community with the MEAN inverse
%   Euclidean distance to the OTHER members of the community
%       a(i,k) = 1/|C_k \ {i}| * sum_{j in C_k \ {i}} 1/(d_ij + epsAff)
%   and is moved to the best community only if its affinity exceeds the
%   affinity of the current community by more than delta. The reassignment
%   is run twice (second pass on the result of the first, "to avoid
%   oscillation"); inside a pass all nodes are scored against the
%   communities as they were at the start of the pass. Modularity is not
%   used in this step.
%
%   [labels, info] = POST_CUT_REASSIGNMENT(Hf, labels, delta, epsAff, labeledMask)
%     Hf          : dF x n fused embeddings
%     labels      : 1 x n community ids
%     delta, epsAff : both 1e-6 in the paper (Table of parameters)
%     labeledMask : logical 1 x n (optional), only used for the statistics
%
%   info.nMoved         : number of nodes whose community changed
%                         (final label different from the label before the step)
%   info.nMovedLabeled  : how many of them belong to the labeled set L
%   info.Kbefore/Kafter : number of non-empty communities before / after

if nargin < 3 || isempty(delta),  delta  = 1e-6; end
if nargin < 4 || isempty(epsAff), epsAff = 1e-6; end
n = size(Hf, 2);
if nargin < 5 || isempty(labeledMask), labeledMask = false(1, n); end
labels = labels(:)';
[~, ~, labels] = unique(labels);
labels = labels(:)';
labels0 = labels;
K = max(labels);

x2 = sum(Hf .^ 2, 1);
chunk = max(1, floor(2.5e7 / n));
for pass = 1:2
    M = sparse(1:n, labels, 1, n, K);
    cnt = full(sum(M, 1));                          % community sizes
    newLabels = labels;
    for s = 1:chunk:n
        ids = s:min(s + chunk - 1, n);
        nb = numel(ids);
        D2 = x2(ids)' + x2 - 2 * (Hf(:, ids)' * Hf);   % nb x n squared distances
        D = sqrt(max(D2, 0));
        inv = 1 ./ (D + epsAff);
        inv(sub2ind(size(inv), 1:nb, ids)) = 0;        % exclude the node itself
        Ssum = inv * M;                                % nb x K
        own = labels(ids);
        denom = repmat(cnt, nb, 1);
        denom(sub2ind(size(denom), 1:nb, own)) = denom(sub2ind(size(denom), 1:nb, own)) - 1;
        score = Ssum ./ max(denom, 1);
        score(denom == 0) = 0;                         % empty community (without i): score 0
        score(:, cnt == 0) = -Inf;
        curScore = score(sub2ind(size(score), 1:nb, own));
        [best, bc] = max(score, [], 2);
        move = (bc' ~= own) & ((best' - curScore) > delta);
        newLabels(ids(move)) = bc(move)';
    end
    labels = newLabels;
end
mv = labels ~= labels0;                 % ids are the same before relabelling
info.nMoved = nnz(mv);
info.nMovedLabeled = nnz(mv & labeledMask(:)');
info.Kbefore = numel(unique(labels0));
info.Kafter  = numel(unique(labels));
[~, ~, labels] = unique(labels);
labels = labels(:)';
end
