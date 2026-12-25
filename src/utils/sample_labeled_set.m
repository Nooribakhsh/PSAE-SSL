function [labeledIdx, labeledLabels] = sample_labeled_set(allLabels, labelFrac, seed, numLabeled)
% SAMPLE_LABELED_SET  Uniform random sampling of the labeled nodes L over the
%   full node set, without enforcing a minimum per community (Section
%   "Implementation details"). The number of labeled nodes is
%   floor(labelFrac * N) (so the exact ratio is slightly below 10% in most
%   datasets, Table "Exact labeling ratio"), unless numLabeled is given.
%
%   [labeledIdx, labeledLabels] = SAMPLE_LABELED_SET(allLabels, labelFrac, seed [, numLabeled])

if nargin < 2 || isempty(labelFrac), labelFrac = 0.10; end
if nargin < 3, seed = 1; end
n = numel(allLabels);
if nargin < 4 || isempty(numLabeled)
    numLabeled = max(1, floor(labelFrac * n + 1e-9));
end
st = rng; rng(seed);
perm = randperm(n);
rng(st);
labeledIdx = sort(perm(1:numLabeled));
labeledLabels = allLabels(labeledIdx);
end
