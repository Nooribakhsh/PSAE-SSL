function [trainIdx, valIdx] = stratified_split(labeledIdx, labels, valFrac, seed)
% STRATIFIED_SPLIT  Split the labeled nodes L into training nodes and a
%   validation subset used only for early stopping (Section "Implementation
%   details"): about valFrac (15%) of the labeled nodes and at least one node,
%   selected by stratified random sampling where the class sizes allow it.
%   Classes with a single labeled node keep it for training unless no other
%   node can be taken. Validation nodes are excluded from L_sup, L_sep, the
%   class centroids and the pseudo-label set P.

if nargin < 4, seed = 1; end
st = rng; rng(seed + 7919);
labeledIdx = labeledIdx(:)';
labels = labels(:)';
nL = numel(labeledIdx);
nVal = min(max(1, round(valFrac * nL)), max(nL - 1, 0));
if nVal == 0
    trainIdx = labeledIdx; valIdx = zeros(1, 0);
    rng(st);
    return
end
classes = unique(labels);
quota = zeros(1, numel(classes));
members = cell(1, numel(classes));
cap = zeros(1, numel(classes));
for t = 1:numel(classes)
    members{t} = labeledIdx(labels == classes(t));
    cap(t) = max(numel(members{t}) - 1, 0);        % keep at least one training node per class
end
ideal = valFrac * cellfun(@numel, members);
quota = min(floor(ideal), cap);
% distribute the remaining validation slots by largest fractional part
while sum(quota) < nVal
    room = find(quota < cap);
    if isempty(room)
        room = find(quota < cellfun(@numel, members));   % last resort: take a class's only node
        if isempty(room), break; end
    end
    [~, j] = max(ideal(room) - quota(room) + 1e-9 * rand(1, numel(room)));
    quota(room(j)) = quota(room(j)) + 1;
end
while sum(quota) > nVal
    j = find(quota > 0, 1, 'last');
    quota(j) = quota(j) - 1;
end
trainIdx = zeros(1, 0); valIdx = zeros(1, 0);
for t = 1:numel(classes)
    mem = members{t}(randperm(numel(members{t})));
    valIdx = [valIdx, mem(1:quota(t))];                    %#ok<AGROW>
    trainIdx = [trainIdx, mem(quota(t) + 1:end)];          %#ok<AGROW>
end
trainIdx = sort(trainIdx);
valIdx = sort(valIdx);
rng(st);
end
