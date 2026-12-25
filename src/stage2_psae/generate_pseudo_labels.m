function [P_idx, P_label, info] = generate_pseudo_labels(Hf, adjList, labeledAll, trainIdx, trainLabels, K, rho, mode, truth, seed)
% GENERATE_PSEUDO_LABELS  Algorithm "Pseudo-label generation and refresh".
%
%   1. cluster the current fused embeddings H^(f): AHC cut at the level of
%      maximum modularity (mode 'ahc', the method) or k-means with the true
%      K (mode 'kmeans', ablation variant "k-means");
%   2. class label l(C_k) of every cluster: the majority class among the
%      (training) labeled nodes in C_k or, when C_k has none, the class of
%      the nearest class centroid computed from the training labeled nodes;
%   3. in every cluster retain the ceil(rho*|C_k|) nodes closest to the
%      cluster centroid (at least one node per cluster) and give them the
%      class label l(C_k); nodes of L (all labeled nodes, validation nodes
%      included) are never added to P.
%
%   Inputs
%     Hf         : dF x n fused embeddings
%     adjList    : graph (for AHC)
%     labeledAll : indices of all labeled nodes L (training + validation)
%     trainIdx, trainLabels : training labeled nodes and their classes
%     K, rho     : number of classes, retention rate (0.20)
%     truth      : optional 1 x n ground-truth labels, ONLY used to fill the
%                  diagnostics in info (never in the training signal)
%
%   Outputs
%     P_idx, P_label : retained pseudo-labeled nodes and their classes
%     info           : cluster labels, Khat, l(C_k) and (if truth given)
%                      purity / accuracy diagnostics

if nargin < 8 || isempty(mode), mode = 'ahc'; end
if nargin < 9, truth = []; end
if nargin < 10, seed = 1; end
n = size(Hf, 2);

switch mode
    case 'ahc'
        res = ahc(Hf, adjList);
        cl = res.labels;
    case 'kmeans'
        cl = simple_kmeans(Hf, K, seed);
        cl = cl(:)';
        [~, ~, cl] = unique(cl);
        cl = cl(:)';
    otherwise
        error('generate_pseudo_labels:mode', 'Unknown mode %s', mode);
end
Kc = max(cl);

% cluster centroids and sizes
M = sparse(1:n, cl, 1, n, Kc);
sz = full(sum(M, 1));
mu = (Hf * M) ./ max(sz, 1);                         % dF x Kc

% class label l(C_k)
trainIdx = trainIdx(:)'; trainLabels = trainLabels(:)';
ell = zeros(1, Kc);
cont = sparse(cl(trainIdx), trainLabels, 1, Kc, K);  % labeled-node counts per cluster/class
[mx, mcls] = max(cont, [], 2);
mx = full(mx); mcls = full(mcls)';
hasLab = mx' > 0;
ell(hasLab) = mcls(hasLab);
if any(~hasLab)
    Mt = sparse(trainIdx, trainLabels, 1, n, K);
    csz = full(sum(Mt, 1));
    present = find(csz > 0);
    cmu = (Hf * Mt(:, present)) ./ csz(present);     % dF x |present| class centroids
    need = find(~hasLab);
    c2 = sum(cmu .^ 2, 1);
    chunk = 4000;
    for s = 1:chunk:numel(need)
        ids = need(s:min(s + chunk - 1, numel(need)));
        D = c2' - 2 * (cmu' * mu(:, ids));            % |present| x |ids|
        [~, j] = min(D, [], 1);
        ell(ids) = present(j);
    end
end

% distance of every node to its cluster centroid
dist = zeros(1, n);
chunk = 100000;
for s = 1:chunk:n
    ids = s:min(s + chunk - 1, n);
    diffs = Hf(:, ids) - mu(:, cl(ids));
    dist(ids) = sqrt(sum(diffs .^ 2, 1));
end

% retain ceil(rho*|C_k|) closest nodes per cluster
[~, ord] = sortrows([cl(:), dist(:)]);
clSorted = cl(ord);
starts = [1, find(diff(clSorted) ~= 0) + 1];
firstOf = zeros(1, Kc);
firstOf(clSorted(starts)) = starts;
rank = (1:n) - firstOf(clSorted) + 1;
keepN = ceil(rho * sz);
keepMask = rank <= keepN(clSorted);
cand = ord(keepMask)';
cand = cand(:)';
isL = false(1, n); isL(labeledAll) = true;
cand = cand(~isL(cand));
P_idx = cand;
P_label = ell(cl(cand));

info.clusterLabels = cl;
info.Khat = Kc;
info.ell = ell;
info.nP = numel(P_idx);
if ~isempty(truth)
    truth = truth(:)';
    U = find(~isL);
    % purity: every cluster mapped to its dominant ground-truth class
    [~, ~, ty] = unique(truth);
    ty = ty(:)';
    contT = accumarray([cl(U)', ty(U)'], 1, [Kc, max(ty)], [], 0, true);
    domCnt = full(max(contT, [], 2))';
    domCls = zeros(1, Kc);
    [~, dc] = max(contT, [], 2); domCls = full(dc)';
    info.purityU = sum(domCnt) / max(numel(U), 1);
    if ~isempty(P_idx)
        pc = cl(P_idx);
        info.purityP = sum(domCls(pc) == ty(P_idx)) / numel(P_idx);
        info.accP = sum(P_label == truth(P_idx)) / numel(P_idx);
    else
        info.purityP = NaN; info.accP = NaN;
    end
    info.accU = NaN;
end
end
