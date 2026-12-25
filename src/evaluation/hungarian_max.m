function assignment = hungarian_max(W)
% HUNGARIAN_MAX  Maximum-weight one-to-one assignment (Kuhn-Munkres,
%   shortest augmenting paths) for a rectangular non-negative matrix.
%
%   assignment = HUNGARIAN_MAX(W)
%     W          : R x C matrix of weights (e.g. a contingency table)
%     assignment : R x 1 vector; assignment(r) = matched column, or 0 when
%                  row r stays unmatched (only possible when R > C)
%
%   Exact for every size. Large problems are split into the connected
%   components of the bipartite graph of non-zero weights first, so that
%   sparse contingency tables (many clusters, few overlaps) stay cheap.

[R, C] = size(W);
assignment = zeros(R, 1);
if R == 0 || C == 0, return; end

S = sparse(W);
% connected components of the bipartite graph (rows 1..R, columns R+1..R+C)
[ri, ci] = find(S);
G = sparse([ri; ci + R], [ci + R; ri], 1, R + C, R + C);
comp = bipartite_components(G);
nComp = max(comp);
for k = 1:nComp
    rows = find(comp(1:R) == k);
    cols = find(comp(R + 1:R + C) == k);
    if isempty(rows) || isempty(cols), continue; end
    sub = full(S(rows, cols));
    a = solve_dense(sub);
    for t = 1:numel(rows)
        if a(t) > 0
            assignment(rows(t)) = cols(a(t));
        end
    end
end
end

function comp = bipartite_components(G)
% Connected components of a sparse symmetric graph (no toolbox needed).
n = size(G, 1);
comp = zeros(n, 1);
nc = 0;
for s = 1:n
    if comp(s) ~= 0, continue; end
    nc = nc + 1;
    comp(s) = nc;
    stack = s;
    while ~isempty(stack)
        v = stack(end); stack(end) = [];
        nb = find(G(:, v));
        nb = nb(comp(nb) == 0);
        comp(nb) = nc;
        stack = [stack; nb(:)]; %#ok<AGROW>
    end
end
end

function a = solve_dense(W)
% Dense Kuhn-Munkres (min-cost, shortest augmenting path form).
[R, C] = size(W);
transposed = false;
if R > C
    W = W';
    [R, C] = size(W);
    transposed = true;
end
cost = max(W(:)) - W;            % minimise (max - weight)
u = zeros(R + 1, 1);
v = zeros(C + 1, 1);
p = zeros(C + 1, 1);
way = zeros(C + 1, 1);
for i = 1:R
    p(1) = i;
    j0 = 1;
    minv = inf(C + 1, 1);
    used = false(C + 1, 1);
    while true
        used(j0) = true;
        i0 = p(j0);
        delta = inf;
        j1 = 0;
        for j = 2:C + 1
            if ~used(j)
                cur = cost(i0, j - 1) - u(i0 + 1 - 1) - v(j);
                if cur < minv(j)
                    minv(j) = cur;
                    way(j) = j0;
                end
                if minv(j) < delta
                    delta = minv(j);
                    j1 = j;
                end
            end
        end
        for j = 1:C + 1
            if used(j)
                if p(j) > 0
                    u(p(j)) = u(p(j)) + delta;
                end
                v(j) = v(j) - delta;
            else
                minv(j) = minv(j) - delta;
            end
        end
        j0 = j1;
        if p(j0) == 0, break; end
    end
    while true
        j1 = way(j0);
        p(j0) = p(j1);
        j0 = j1;
        if j0 == 1, break; end
    end
end
a = zeros(R, 1);
for j = 2:C + 1
    if p(j) > 0
        a(p(j)) = j - 1;
    end
end
if transposed
    b = zeros(C, 1);
    for r = 1:R
        if a(r) > 0, b(a(r)) = r; end
    end
    a = b;
end
end
