function r = evaluate_partition(adjList, trueLabels, predLabels)
% EVALUATE_PARTITION  The four community-level metrics of the manuscript
%   (Section "Evaluation metrics"): NMI, ARI, ACC and modularity Q.
%   All are computed over ALL nodes of the network. Q uses the symmetrized
%   binary adjacency matrix (also for the directed graphs) and gamma = 1.

r.NMI = compute_nmi(trueLabels, predLabels);
r.ARI = compute_ari(trueLabels, predLabels);
r.ACC = compute_acc(trueLabels, predLabels);
r.Q   = compute_modularity(adjList, predLabels);
end
