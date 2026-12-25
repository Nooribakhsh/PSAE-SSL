function labels = make_dblp_labels(cmtyFile, origEdgeFile, bundledEdgeFile, outFile)
% MAKE_DBLP_LABELS  Single-label (hard) partition of the overlapping DBLP
%   ground truth, as described in Section "Datasets" of the manuscript:
%   every node is assigned to the SMALLEST community that contains it (ties
%   broken by the lowest community index). Community indices are the line
%   numbers of the SNAP community file, so K = 13,477.
%
%   labels = MAKE_DBLP_LABELS(cmtyFile, origEdgeFile, bundledEdgeFile, outFile)
%     cmtyFile        : SNAP  com-dblp.all.cmty.txt
%     origEdgeFile    : SNAP  com-dblp.ungraph.txt   (original node ids)
%     bundledEdgeFile : data/dblp/edges.txt          (ids 1..317080)
%     outFile         : data/dblp/labels.txt to write
%
%   The SNAP node ids are not contiguous. They are mapped to 1..n by sorting
%   the distinct ids of the original edge file; the function CHECKS that the
%   re-indexed edge set equals the bundled edges.txt and stops otherwise, so
%   labels can never be attached to a different node numbering.

% ---- node id map and consistency check against the bundled graph ----
E0 = read_pairs(origEdgeFile);
ids = unique(E0(:));
n = numel(ids);
lookup = zeros(max(ids) + 1, 1);
lookup(ids + 1) = 1:n;
E1 = lookup(E0 + 1);
E1 = unique(sort(E1, 2), 'rows');
Eb = read_pairs(bundledEdgeFile);
Eb = unique(sort(Eb, 2), 'rows');
if ~isequal(E1, Eb)
    error('make_dblp_labels:indexMismatch', ...
        ['Re-indexing the SNAP edge file by sorted ids does not reproduce %s; ' ...
         'the bundled graph uses a different node numbering.'], bundledEdgeFile);
end

% ---- smallest-community rule ----
fid = fopen(cmtyFile, 'r');
if fid < 0, error('make_dblp_labels:open', 'Cannot open %s', cmtyFile); end
bestSize = inf(1, n);
labels = zeros(1, n);
c = 0;
while true
    line = fgetl(fid);
    if ~ischar(line), break; end
    v = sscanf(line, '%f')';
    if isempty(v), continue; end
    c = c + 1;
    sz = numel(v);
    mem = lookup(v + 1)';
    mem = mem(mem > 0);
    upd = sz < bestSize(mem);              % strictly smaller: ties keep the lowest index
    bestSize(mem(upd)) = sz;
    labels(mem(upd)) = c;
end
fclose(fid);
if any(labels == 0)
    error('make_dblp_labels:uncovered', '%d nodes belong to no community.', nnz(labels == 0));
end
if nargin >= 4 && ~isempty(outFile)
    fid = fopen(outFile, 'w'); fprintf(fid, '%d\n', labels); fclose(fid);
end
fprintf('DBLP: %d communities in the file, %d of them used as labels (K = %d).\n', ...
    c, numel(unique(labels)), c);
end

function E = read_pairs(f)
fid = fopen(f, 'r');
if fid < 0, error('make_dblp_labels:open', 'Cannot open %s', f); end
C = textscan(fid, '%f %f', 'CommentStyle', '#', 'CollectOutput', true);
fclose(fid);
E = C{1};
end
