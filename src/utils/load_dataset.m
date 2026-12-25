function [adjList, labels, K] = load_dataset(name, dataRoot)
% LOAD_DATASET  Load a benchmark dataset from data/<name>/.
%
%   [adjList, labels, K] = LOAD_DATASET(name, dataRoot)
%
%   name     : karate, dolphins (or dolphin), football, polbooks, polblogs,
%              email, cora, citeseer, pubmed or dblp
%   dataRoot : path to the data folder
%
% Directed graphs (Table of benchmark datasets): Polblogs, Email, CiteSeer.

key = lower(strtrim(name));
if strcmp(key, 'dolphin'), key = 'dolphins'; end

directedSets = {'polblogs', 'email', 'citeseer'};
directed = any(strcmp(key, directedSets));

folder = fullfile(dataRoot, key);
% fall back to singular folder name if present
if ~exist(folder, 'dir') && strcmp(key, 'dolphins')
    alt = fullfile(dataRoot, 'dolphin');
    if exist(alt, 'dir'), folder = alt; end
end

labelFile = fullfile(folder, 'labels.txt');
edgeFile  = fullfile(folder, 'edges.txt');

if strcmp(key, 'dblp') && ~exist(labelFile, 'file')
    error('load_dataset:dblpLabels', ['data/dblp/labels.txt is missing. Create it with make_dblp_labels(' ...
        'cmtyFile, origEdgeFile, bundledEdgeFile, outFile) from the SNAP files com-dblp.all.cmty.txt and com-dblp.ungraph.txt.']);
end
if exist(labelFile, 'file')
    labels = load_labels(labelFile);
    n = numel(labels);
else
    labels = [];
    fid=fopen(edgeFile,'r'); C=textscan(fid,'%f %f','CommentStyle','#','CollectOutput',true); fclose(fid); E=C{1};
    n = max(E(:));
end

adjList = load_graph(edgeFile, n, directed);

if isempty(labels)
    K = 0;
else
    K = numel(unique(labels));
end
% DBLP: labels.txt must hold the hard partition of the overlapping ground truth
% (each node -> smallest community containing it, ties -> lowest index; see
% make_dblp_labels.m). Community ids are the line numbers of the SNAP file, so
% the number of classes is K = 13,477 even though fewer ids occur as labels.
if strcmp(key, 'dblp')
    K = max(13477, max(labels));
end
end
