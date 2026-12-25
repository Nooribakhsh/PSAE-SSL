function [Lsep, dHf] = separation_loss_and_grad(Hf, classIdxCell, margin)
% SEPARATION_LOSS_AND_GRAD  Centroid-margin separation loss (Equation eq_sep):
%
%   L_sep = 2/(K(K-1)) * sum_{a<b} max(0, m - ||mu_a - mu_b||_2^2)
%
%   mu_a is the mean fused embedding of the nodes of class a in L u P (equal
%   unit weight for labeled and pseudo-labeled nodes), recomputed from the
%   current embeddings at every call. Classes without any node are skipped;
%   K is the number of classes (numel(classIdxCell)).
%
%   Hf          : dF x N fused embeddings
%   classIdxCell: 1 x K cell, classIdxCell{k} = node indices of class k
%   dHf         : gradient of L_sep w.r.t. Hf

K = numel(classIdxCell);
[dF, N] = size(Hf);
dHf = zeros(dF, N);
sizes = cellfun(@numel, classIdxCell);
active = find(sizes > 0);
Ka = numel(active);
Lsep = 0;
if Ka < 2, return; end

% class centroids
rows = cell2mat(cellfun(@(c) c(:), classIdxCell(active), 'UniformOutput', false)');
cols = repelem(1:Ka, sizes(active))';
M = sparse(rows, cols, 1, N, Ka);
mu = (Hf * M) ./ sizes(active);                 % dF x Ka

coeff = 2 / (K * max(K - 1, 1));
mu2 = sum(mu .^ 2, 1);
dMu = zeros(dF, Ka);
blk = 2048;
for s = 1:blk:Ka
    ib = s:min(s + blk - 1, Ka);
    D2 = mu2(ib)' + mu2 - 2 * (mu(:, ib)' * mu);          % |ib| x Ka
    Hm = margin - D2;
    Hm(Hm < 0) = 0;
    Hm(sub2ind(size(Hm), 1:numel(ib), ib)) = 0;            % no self pairs
    Lsep = Lsep + 0.5 * coeff * sum(Hm(:));                % each pair counted twice overall
    W = double(Hm > 0);                                    % active hinge pairs
    % d/dmu_a of sum over pairs: -2*coeff*(mu_a - mu_b) for every active partner b
    dMu(:, ib) = dMu(:, ib) - 2 * coeff * (mu(:, ib) .* sum(W, 2)' - mu * W');
end
% rows of D2 over ib cover every ordered pair once; the pair sum above counts
% each unordered pair twice, hence the factor 0.5 for the loss; the gradient
% with respect to mu_a collects all pairs (a,b) exactly once through row a.
sa = sizes(active);
dHf(:, rows) = dMu(:, cols) ./ sa(cols);
end
