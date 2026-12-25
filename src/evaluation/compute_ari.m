function ari = compute_ari(trueLabels, predLabels)
% COMPUTE_ARI  Adjusted Rand Index (Equation eq_ARI of the manuscript).
%
%   ARI = ( sum_ij C(n_ij,2) - [sum_i C(a_i,2) * sum_j C(b_j,2)] / C(n,2) ) /
%         ( 0.5*[sum_i C(a_i,2) + sum_j C(b_j,2)] - [..]/C(n,2) )

trueLabels = trueLabels(:);
predLabels = predLabels(:);
n = numel(trueLabels);
[~, ~, iy] = unique(trueLabels);
[~, ~, ic] = unique(predLabels);
cont = accumarray([iy, ic], 1, [], [], 0, true);   % sparse contingency table
nij = nonzeros(cont);
a = full(sum(cont, 2));
b = full(sum(cont, 1))';

c2 = @(x) x .* (x - 1) / 2;
sumNij = sum(c2(nij));
sumA   = sum(c2(a));
sumB   = sum(c2(b));
tot    = c2(n);

expected = sumA * sumB / tot;
maxIdx   = 0.5 * (sumA + sumB);
den = maxIdx - expected;
if den == 0
    ari = 1;     % both partitions trivial (all nodes together or all apart)
else
    ari = (sumNij - expected) / den;
end
end
