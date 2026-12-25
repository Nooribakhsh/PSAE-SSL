function [model, history] = train_psae(Z0, adjList, labeledIdx, labeledLabels, K, hp)
% TRAIN_PSAE  Stage 2 of PSAE-SSL (Algorithm "PSAE semi-supervised training"):
%   unsupervised pretraining with L_rec, then semi-supervised fine-tuning
%   with L_rec + L_sup + L_sep, pseudo-labels refreshed every T epochs.
%
%   [model, history] = TRAIN_PSAE(Z0, adjList, labeledIdx, labeledLabels, K, hp)
%
%   Z0            : n x d Node2Vec embeddings
%   labeledIdx    : labeled nodes L (all of them, validation nodes included)
%   labeledLabels : their classes in 1..K
%   hp            : hyper-parameters (see defaults below and get_user_settings)
%
%   hp.batchSize     0 / >= n : full batch; otherwise mini-batches of that size
%   hp.pseudoMode    'ahc' (method) | 'kmeans' (ablation) | 'none' (-pseudo)
%   hp.truth         optional 1 x n ground truth, ONLY for logging the
%                    pseudo-label quality (history.pseudo), never for training
%
%   history.Hf       dF x n final fused embeddings (best validation snapshot)
%   history.pseudo   struct array with one entry per pseudo-label refresh

if nargin < 6, hp = struct(); end
hp = dflt(hp, 'branchLatentSizes', {[64 32], [64 32], [64 32]});
hp = dflt(hp, 'fusionDim', 32);
hp = dflt(hp, 'outputActivation', 'linear');
hp = dflt(hp, 'lambdaRec', 1);
hp = dflt(hp, 'lambdaSup', 0.5);
hp = dflt(hp, 'lambdaSep', 1);
hp = dflt(hp, 'margin', 1.0);
hp = dflt(hp, 'maxEpochsPretrain', 1000);
hp = dflt(hp, 'maxEpochsFinetune', 1000);
hp = dflt(hp, 'minEpochsFinetune', 0);
hp = dflt(hp, 'patience', 10);
hp = dflt(hp, 'lr', 1e-3);
hp = dflt(hp, 'ftLrScale', 1);            % 1 = same learning rate in both phases
hp = dflt(hp, 'sepWarmupEpochs', 0);      % 0 = no warm-up of the separation loss
hp = dflt(hp, 'pretrainAsCandidate', false);
hp = dflt(hp, 'beta1', 0.9);
hp = dflt(hp, 'beta2', 0.999);
hp = dflt(hp, 'epsAdam', 1e-8);
hp = dflt(hp, 'weightDecay', 1e-4);
hp = dflt(hp, 'valFrac', 0.15);
hp = dflt(hp, 'pseudoT', 5);
hp = dflt(hp, 'pseudoRetain', 0.20);
hp = dflt(hp, 'pseudoMode', 'ahc');
hp = dflt(hp, 'batchSize', 0);
hp = dflt(hp, 'labeledPerBatch', []);
hp = dflt(hp, 'evalChunk', 4096);
hp = dflt(hp, 'truth', []);
hp = dflt(hp, 'seed', 1);
hp = dflt(hp, 'verbose', true);

rng(hp.seed);
X = Z0';                                  % d x n, columns are nodes
[dInput, n] = size(X);
bs = hp.batchSize;
if bs <= 0 || bs >= n, bs = n; end
nLab = hp.labeledPerBatch;
if isempty(nLab), nLab = floor(bs / 4); end
chunk = hp.evalChunk;
ahp = struct('lr', hp.lr, 'beta1', hp.beta1, 'beta2', hp.beta2, ...
             'eps', hp.epsAdam, 'weightDecay', hp.weightDecay);

model = psae_init(dInput, hp.branchLatentSizes, hp.fusionDim, K, hp.outputActivation);
moments = init_adam_moments(model);

history.pretrainLoss = [];
history.finetuneLoss = [];
history.finetuneValLoss = [];
history.pseudo = struct('epoch', {}, 'nP', {}, 'Khat', {}, 'purityU', {}, ...
                        'purityP', {}, 'accP', {}, 'jaccard', {});

%% ---------------- Phase 1: unsupervised pretraining (L_rec only) ----------------
lambda0 = struct('rec', hp.lambdaRec, 'sup', 0, 'sep', 0);
emptySep = cell(1, K);
t = 0; bestLoss = Inf; noImprove = 0;
for epoch = 1:hp.maxEpochsPretrain
    perm = randperm(n);
    nB = ceil(n / bs);
    epochLoss = 0;
    for bi = 1:nB
        idx = perm((bi - 1) * bs + 1:min(bi * bs, n));
        Xb = X(:, idx);
        t = t + 1;
        out = psae_forward(model, Xb);
        l = compute_losses(out, Xb, [], [], emptySep, lambda0, hp.margin);
        g = psae_backward(model, out, Xb, [], [], emptySep, lambda0, hp.margin);
        [model, moments] = apply_adam_to_model(model, g, moments, t, ahp);
        epochLoss = epochLoss + l.rec * numel(idx);
    end
    epochLoss = epochLoss / n;
    history.pretrainLoss(end + 1) = epochLoss;
    if epochLoss < bestLoss - 1e-6
        bestLoss = epochLoss; noImprove = 0;
    else
        noImprove = noImprove + 1;
    end
    if noImprove >= hp.patience, break; end
end
if hp.verbose
    fprintf('[Stage2:pretrain] %d epochs, rec=%.5f\n', numel(history.pretrainLoss), history.pretrainLoss(end));
end

%% ---------------- labeled set: training / validation ----------------
labeledIdx = labeledIdx(:)'; labeledLabels = labeledLabels(:)';
[trainIdx, valIdx] = stratified_split(labeledIdx, labeledLabels, hp.valFrac, hp.seed);
labFull = zeros(1, n);
labFull(labeledIdx) = labeledLabels;
trainLabelsVec = labFull(trainIdx);
isTrain = false(1, n); isTrain(trainIdx) = true;
labTrainOnly = labFull .* isTrain;        % labels visible to L_sup and L_sep
history.trainIdx = trainIdx;
history.valIdx = valIdx;

%% ---------------- Phase 2: semi-supervised fine-tuning ----------------
lambda = struct('rec', hp.lambdaRec, 'sup', hp.lambdaSup, 'sep', hp.lambdaSep);
ahp.lr = ahp.lr * hp.ftLrScale;
moments = init_adam_moments(model);
t = 0;
Pprev = [];
classIdxGlobal = build_class_idx_cell(trainIdx, trainLabelsVec, zeros(1, 0), zeros(1, 0), K);

if hp.pretrainAsCandidate
    bestModel = model;
    bestVal = eval_total_loss(model, X, labFull, valIdx, classIdxGlobal, lambda, hp.margin, chunk);
else
    bestModel = model; bestVal = Inf;
end
noImprove = 0;

for epoch = 1:hp.maxEpochsFinetune
    % ---- pseudo-label refresh: first fine-tuning epoch, then every T epochs ----
    if ~strcmp(hp.pseudoMode, 'none') && (epoch == 1 || mod(epoch, hp.pseudoT) == 0)
        Hf = forward_hf(model, X, chunk);
        [P_idx, P_label, pinfo] = generate_pseudo_labels(Hf, adjList, labeledIdx, trainIdx, ...
            trainLabelsVec, K, hp.pseudoRetain, hp.pseudoMode, hp.truth, hp.seed + epoch);
        classIdxGlobal = build_class_idx_cell(trainIdx, trainLabelsVec, P_idx, P_label, K);
        rec.epoch = epoch; rec.nP = pinfo.nP; rec.Khat = pinfo.Khat;
        rec.purityU = getf(pinfo, 'purityU', NaN);
        rec.purityP = getf(pinfo, 'purityP', NaN);
        rec.accP = getf(pinfo, 'accP', NaN);
        if isempty(Pprev)
            rec.jaccard = NaN;
        else
            rec.jaccard = numel(intersect(Pprev, P_idx)) / max(numel(union(Pprev, P_idx)), 1);
        end
        Pprev = P_idx;
        history.pseudo(end + 1) = rec;
    end

    lamE = lambda;
    if hp.sepWarmupEpochs > 0
        lamE.sep = lambda.sep * min(1, epoch / hp.sepWarmupEpochs);
    end

    perm = randperm(n);
    nB = ceil(n / bs);
    epochLoss = 0;
    for bi = 1:nB
        idx = perm((bi - 1) * bs + 1:min(bi * bs, n));
        if bs < n && nLab > 0 && ~isempty(trainIdx)
            extra = trainIdx(randperm(numel(trainIdx), min(nLab, numel(trainIdx))));
            idx = union(idx, extra);
            idx = idx(randperm(numel(idx)));
        end
        nb = numel(idx);
        Xb = X(:, idx);
        labLocal = labTrainOnly(idx);
        localTrain = find(labLocal > 0);
        map = zeros(1, n); map(idx) = 1:nb;
        sepLocal = cell(1, K);
        for k = 1:K
            ck = classIdxGlobal{k};
            if isempty(ck), continue; end
            loc = map(ck);
            sepLocal{k} = loc(loc > 0);
        end
        t = t + 1;
        out = psae_forward(model, Xb);
        l = compute_losses(out, Xb, labLocal, localTrain, sepLocal, lamE, hp.margin);
        g = psae_backward(model, out, Xb, labLocal, localTrain, sepLocal, lamE, hp.margin);
        [model, moments] = apply_adam_to_model(model, g, moments, t, ahp);
        epochLoss = epochLoss + l.total;
    end
    history.finetuneLoss(end + 1) = epochLoss / nB;

    % ---- validation loss: total loss with L_sup on the held-out labeled nodes ----
    valTotal = eval_total_loss(model, X, labFull, valIdx, classIdxGlobal, lambda, hp.margin, chunk);
    history.finetuneValLoss(end + 1) = valTotal;
    if valTotal < bestVal - 1e-6
        bestVal = valTotal; noImprove = 0; bestModel = model;
    else
        noImprove = noImprove + 1;
    end
    if noImprove >= hp.patience && epoch >= hp.minEpochsFinetune
        break
    end
end
if isinf(bestVal), bestModel = model; end
model = bestModel;
if hp.verbose
    fprintf('[Stage2:finetune] %d epochs, best val=%.5f\n', numel(history.finetuneLoss), bestVal);
end
history.Hf = forward_hf(model, X, chunk);         % dF x n
end

% ======================================================================
function Hf = forward_hf(model, X, chunk)
n = size(X, 2);
Hf = [];
for s = 1:chunk:n
    e = min(s + chunk - 1, n);
    out = psae_forward(model, X(:, s:e));
    if isempty(Hf), Hf = zeros(size(out.Hf, 1), n); end
    Hf(:, s:e) = out.Hf;
end
end

function total = eval_total_loss(model, X, labFull, valIdx, classIdxGlobal, lambda, margin, chunk)
% Total loss (Equation eq_tot) on the whole graph: L_rec over all nodes,
% L_sup over the held-out validation nodes, L_sep from the current centroids.
n = size(X, 2);
K = model.numClasses;
recSum = 0; Hf = [];
for s = 1:chunk:n
    e = min(s + chunk - 1, n);
    out = psae_forward(model, X(:, s:e));
    d = out.Xhat - X(:, s:e);
    recSum = recSum + sum(d(:) .^ 2);
    if isempty(Hf), Hf = zeros(size(out.Hf, 1), n); end
    Hf(:, s:e) = out.Hf;
end
Lrec = recSum / n;
Lsup = 0;
if ~isempty(valIdx) && lambda.sup ~= 0
    logits = model.clf.W * Hf(:, valIdx) + model.clf.b;
    logits = logits - max(logits, [], 1);
    p = exp(logits); p = p ./ sum(p, 1);
    nv = numel(valIdx);
    lin = sub2ind([K, nv], labFull(valIdx), 1:nv);
    Lsup = -sum(log(max(p(lin), 1e-10))) / nv;
end
Lsep = 0;
if lambda.sep ~= 0
    Lsep = separation_loss_and_grad(Hf, classIdxGlobal, margin);
end
total = lambda.rec * Lrec + lambda.sup * Lsup + lambda.sep * Lsep;
end

function hp = dflt(hp, f, v)
if ~isfield(hp, f) || (isempty(hp.(f)) && ~isempty(v))
    hp.(f) = v;
end
end

function v = getf(s, f, d)
if isfield(s, f) && ~isempty(s.(f)), v = s.(f); else, v = d; end
end
