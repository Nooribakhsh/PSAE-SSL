function res = ahc(Hf, adjList)
% AHC  Stage 3: sparse (adjacency-constrained) single-linkage
%   agglomerative hierarchical clustering with a modularity-maximizing cut.
%
%   res = AHC(Hf, adjList)
%     Hf      : dF x n fused embeddings H^(f) (used as they are, no
%               standardization)
%     adjList : n x 1 cell array (graph adjacency lists)
%
%   The candidate pairs are the edges of the graph (symmetrized). Under
%   single linkage the distance between two adjacent communities is the
%   smallest embedding distance d_ij over candidate pairs between them, so
%   the dendrogram is obtained by processing the candidate pairs in order of
%   increasing d_ij (Kruskal). The merging stops when no two communities are
%   adjacent. The modularity Q of every level of the dendrogram is computed
%   incrementally and the level with the maximum Q is selected; the number of
%   communities is NOT an input. Nodes without any incident edge cannot be
%   merged; they are assigned, after the cut, to the community with the
%   nearest centroid (Euclidean distance).
%
%   res.labels    : 1 x n community ids in 1..Khat
%   res.Khat      : predicted number of communities
%   res.bestLevel : index of the selected dendrogram level (number of merges)
%   res.numMerges : total number of merges of the dendrogram
%   res.Qbest     : modularity of the selected level (before isolate step)
%   res.isolated  : logical 1 x n, nodes without incident edge

n = size(Hf, 2);
edges = adjlist_to_edgelist(adjList);
m = size(edges, 1);
deg = accumarray([edges(:); ], 1, [n, 1]);   % degree in the symmetrized graph
isolated = (deg == 0)';

if m == 0
    labels = (1:n);
    labels = assign_isolates(Hf, labels, isolated);
    res = pack(labels, 0, 0, 0, isolated);
    return
end

% ---- candidate distances d_ij (Equation eq_euclidean) ----
d = zeros(m, 1);
chunk = 200000;
for s = 1:chunk:m
    e = min(s + chunk - 1, m);
    diffs = Hf(:, edges(s:e, 1)) - Hf(:, edges(s:e, 2));
    d(s:e) = sqrt(sum(diffs .^ 2, 1))';
end
[~, ord] = sort(d, 'ascend');
E = edges(ord, :);

% ---- Kruskal with union by size, no path compression: the forest keeps the
% merge time lt(x) at which x was attached below its parent ----
parent = 1:n;
sz = ones(1, n);
lt = inf(1, n);
dsum = deg(:)';                       % degree mass of the current root clusters
S = sum(double(deg) .^ 2);            % sum_c d_c^2 at level 0
S_levels = zeros(1, n);
J = 0;
for t = 1:m
    a = E(t, 1); b = E(t, 2);
    while parent(a) ~= a, a = parent(a); end
    while parent(b) ~= b, b = parent(b); end
    if a ~= b
        J = J + 1;
        if sz(a) < sz(b), tmp = a; a = b; b = tmp; end   % a is the larger
        S = S + 2 * dsum(a) * dsum(b);
        parent(b) = a;
        lt(b) = J;
        sz(a) = sz(a) + sz(b);
        dsum(a) = dsum(a) + dsum(b);
        S_levels(J) = S;
    end
end
S_levels = [sum(double(deg) .^ 2), S_levels(1:J)];     % levels 0..J

% ---- number of graph edges that are internal at every level ----
T = connect_time(edges(:, 1), edges(:, 2), parent, lt);
Tf = T(isfinite(T));
inCount = accumarray(Tf, 1, [max(J, 1), 1]);
Ein = [0; cumsum(inCount(1:J))]';                      % levels 0..J
Q = Ein / m - S_levels / (4 * m ^ 2);
[Qbest, k] = max(Q);
bestLevel = k - 1;

% ---- cut: attach every node to its root using links with time <= bestLevel ----
cur = 1:n;
while true
    up = lt(cur) <= bestLevel;
    if ~any(up), break; end
    cur(up) = parent(cur(up));
end
[~, ~, labels] = unique(cur);
labels = labels(:)';
labels = assign_isolates(Hf, labels, isolated);
res = pack(labels, bestLevel, J, Qbest, isolated);
end

function res = pack(labels, bestLevel, J, Qbest, isolated)
[~, ~, labels] = unique(labels(:)');
res.labels = labels(:)';
res.Khat = max(labels);
res.bestLevel = bestLevel;
res.numMerges = J;
res.Qbest = Qbest;
res.isolated = isolated;
end

function T = connect_time(a, b, parent, lt)
% Merge time at which the two endpoints of every edge became connected
% (Inf if they are never connected). Vectorized walk up the forest.
m = numel(a);
T = zeros(m, 1);
act = a ~= b;
while any(act)
    ia = find(act);
    aa = a(ia); bb = b(ia);
    ta = lt(aa)'; tb = lt(bb)';
    dead = isinf(ta) & isinf(tb);          % two different roots: never connected
    T(ia(dead)) = Inf;
    act(ia(dead)) = false;
    keep = ~dead;
    ia = ia(keep); aa = aa(keep); bb = bb(keep); ta = ta(keep); tb = tb(keep);
    moveA = ta <= tb;
    a(ia(moveA)) = parent(aa(moveA));
    T(ia(moveA)) = ta(moveA);
    b(ia(~moveA)) = parent(bb(~moveA));
    T(ia(~moveA)) = tb(~moveA);
    act(ia) = a(ia) ~= b(ia);
end
end

function labels = assign_isolates(Hf, labels, isolated)
% Nodes without incident edge join the community with the nearest centroid.
iso = find(isolated);
if isempty(iso), return; end
reg = find(~isolated);
if isempty(reg)
    return
end
[~, ~, lab] = unique(labels(reg));
K = max(lab);
dF = size(Hf, 1);
M = sparse(reg, lab, 1, size(Hf, 2), K);
cnt = full(sum(M, 1));
mu = (Hf * M) ./ max(cnt, 1);                     % dF x K centroids
c2 = sum(mu .^ 2, 1);
regLabels = labels(reg);
[uL, ~, ~] = unique(regLabels);
chunk = 2000;
for s = 1:chunk:numel(iso)
    ids = iso(s:min(s + chunk - 1, numel(iso)));
    X = Hf(:, ids);
    D = c2' - 2 * (mu' * X);                      % K x |ids| (||x||^2 is constant)
    [~, j] = min(D, [], 1);
    labels(ids) = uL(j);
end
end
