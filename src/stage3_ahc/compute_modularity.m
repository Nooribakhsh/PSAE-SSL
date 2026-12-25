function Q = compute_modularity(adjList, labels)
% COMPUTE_MODULARITY  Newman-Girvan modularity (Equation eq_Q):
%
%     Q = sum_c [ e_c/m - (d_c/(2m))^2 ]
%
%   with the symmetrized, unweighted adjacency matrix (directed graphs are
%   symmetrized, self-loops removed). No resolution parameter is used.

edges = adjlist_to_edgelist(adjList);
m = size(edges, 1);
if m == 0
    Q = 0;
    return
end
n = numel(adjList);
deg = accumarray([edges(:, 1); edges(:, 2)], 1, [n, 1]);

labels = labels(:)';
[~, ~, lab] = unique(labels);
lab = lab(:)';
K = max(lab);
same = lab(edges(:, 1)) == lab(edges(:, 2));
ec = accumarray(lab(edges(same, 1))', 1, [K, 1]);
dc = accumarray(lab', deg, [K, 1]);
Q = sum(ec / m - (dc / (2 * m)) .^ 2);
end
