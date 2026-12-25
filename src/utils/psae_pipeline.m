function r = psae_pipeline(adjList, allLabels, K, cfg, seed, opts)
% PSAE_PIPELINE  One full PSAE-SSL run: Stage 1 (Node2Vec) -> Stage 2 (PSAE,
%   pretraining + semi-supervised fine-tuning) -> Stage 3 (AHC with the
%   modularity-maximizing cut + post-cut reassignment) -> NMI, ARI, ACC, Q.
%
%   r = PSAE_PIPELINE(adjList, allLabels, K, cfg, seed, opts)
%
%   K is the number of ground-truth classes. It sizes the classifier and the
%   community-to-branch map; the final clustering (AHC) does NOT receive it,
%   only the variant 'k-means' and the baseline 'N2V+kmeans' do.
%
%   opts (all optional)
%     .variant     'full' (default) | '-Node2Vec' | 'SAE' | '-sep' | '-SSL' |
%                  'k-means' | '-pseudo' | '-reassign' |
%                  'N2V+AHC' | 'N2V+kmeans'   (controlled baselines: PSAE
%                  replaced by the identity mapping on Z^(0))
%     .B           number of branches (default cfg.B = 3)
%     .labelFrac   labeling ratio (default usr.labelFrac)
%     .numLabeled  explicit number of labeled nodes (overrides labelFrac)
%     .labelSeed   seed of the labeled-node split (default: seed; the manuscript
%                  keeps ONE split per dataset and varies only the model
%                  seed, so experiment scripts pass a fixed labelSeed)
%     .rho         pseudo-label retention rate (default usr.pseudoRetain)
%     .Z0          precomputed Node2Vec embedding (skips Stage 1)
%     .computeSep  also compute the separability metrics before / after
%     .keepEmb     return Z0 and Hf
%     .logPseudo   log pseudo-label purity / accuracy / overlap (uses the
%                  ground truth for logging only)

if nargin < 6, opts = struct(); end
usr = get_user_settings();
variant   = getf(opts, 'variant', 'full');
B         = getf(opts, 'B', getf(cfg, 'B', usr.B));
labelFrac = getf(opts, 'labelFrac', usr.labelFrac);
labelSeed = getf(opts, 'labelSeed', seed);
rho       = getf(opts, 'rho', usr.pseudoRetain);
Z0given   = getf(opts, 'Z0', []);
computeSep = getf(opts, 'computeSep', false);
keepEmb   = getf(opts, 'keepEmb', false);
logPseudo = getf(opts, 'logPseudo', false);
verbose   = getf(opts, 'verbose', true);

n = numel(adjList);
allLabels = allLabels(:)';

% ---- labeled set L: uniform sampling, floor(0.1 N) nodes ----
[labeledIdx, labeledLabels] = sample_labeled_set(allLabels, labelFrac, labelSeed, getf(opts, 'numLabeled', []));
labeledMask = false(1, n); labeledMask(labeledIdx) = true;

% ---- Stage 1: Node2Vec (or the structural features of the -Node2Vec variant) ----
tTrain = tic;
switch variant
    case '-Node2Vec'
        Z0 = adjlist_to_features(adjList, cfg.n2v.d, seed);
    otherwise
        if isempty(Z0given)
            n2v = get_n2v_options(cfg, n, seed);
            Z0 = node2vec(adjList, n2v);
        else
            Z0 = Z0given;
        end
end

% ---- Stage 2 ----
r = struct();
identityVariant = any(strcmp(variant, {'N2V+AHC', 'N2V+kmeans'}));
if identityVariant
    Hf = Z0';                                        % PSAE replaced by the identity mapping
    stage2 = struct('pseudo', []);
else
    hp = struct();
    Bused = B;
    if strcmp(variant, 'SAE'), Bused = 1; end
    hp.branchLatentSizes = repmat({cfg.layers}, 1, Bused);
    hp.fusionDim  = cfg.fusionDim;
    hp.outputActivation = 'linear';
    hp.lambdaRec = cfg.lambda.rec;
    hp.lambdaSup = cfg.lambda.sup;
    hp.lambdaSep = cfg.lambda.sep;
    hp.margin = cfg.margin;
    hp.weightDecay = cfg.wd;
    hp.patience = usr.patience;  hp.lr = usr.lr;  hp.valFrac = usr.valFrac;
    hp.beta1 = usr.beta1; hp.beta2 = usr.beta2; hp.epsAdam = usr.epsAdam;
    hp.ftLrScale = usr.ftLrScale; hp.sepWarmupEpochs = usr.sepWarmupEpochs;
    hp.pretrainAsCandidate = usr.pretrainAsCandidate;
    hp.pseudoT = usr.pseudoT; hp.pseudoRetain = rho;
    hp.pseudoMode = 'ahc';
    hp.batchSize = cfg.batchSize;
    hp.seed = seed; hp.verbose = verbose;
    bud = get_training_budget(cfg.name, n);
    hp.maxEpochsPretrain = bud.maxEpochsPretrain;
    hp.maxEpochsFinetune = bud.maxEpochsFinetune;
    hp.minEpochsFinetune = bud.minEpochsFinetune;
    if logPseudo, hp.truth = allLabels; end
    switch variant
        case '-sep',      hp.lambdaSep = 0;
        case '-SSL',      hp.lambdaSup = 0;
        case 'k-means',   hp.pseudoMode = 'kmeans';
        case '-pseudo',   hp.pseudoMode = 'none';
    end
    if rho <= 0, hp.pseudoMode = 'none'; end
    [~, stage2] = train_psae(Z0, adjList, labeledIdx, labeledLabels, K, hp);
    Hf = stage2.Hf;                                  % dF x n
end
trainTime = toc(tTrain);

% ---- Stage 3 ----
tInfer = tic;
r.nMoved = 0; r.nMovedLabeled = 0; r.Kbefore = NaN; r.Kafter = NaN;
switch variant
    case {'k-means', 'N2V+kmeans'}
        predLabels = simple_kmeans(Hf, K, seed);
        predLabels = predLabels(:)';
        Kbefore = numel(unique(predLabels)); Kafter = Kbefore;
    case '-reassign'
        res = ahc(Hf, adjList);
        predLabels = res.labels;
        Kbefore = res.Khat; Kafter = res.Khat;
    otherwise
        res = ahc(Hf, adjList);
        Kbefore = res.Khat;
        [predLabels, info] = post_cut_reassignment(Hf, res.labels, usr.reassignDelta, usr.reassignEps, labeledMask);
        Kafter = info.Kafter;
        r.nMoved = info.nMoved; r.nMovedLabeled = info.nMovedLabeled;
end
inferTime = toc(tInfer);
r.Kbefore = Kbefore; r.Kafter = Kafter;

% ---- metrics over all nodes ----
m = evaluate_partition(adjList, allLabels, predLabels);
r.NMI = m.NMI; r.ARI = m.ARI; r.ACC = m.ACC; r.Q = m.Q;
r.Khat = numel(unique(predLabels));
r.trueK = K;
r.predLabels = predLabels;
r.labeledIdx = labeledIdx;
r.trainTime = trainTime;
r.inferTime = inferTime;
r.seed = seed;
r.variant = variant;
r.B = B;
r.labelFrac = labelFrac;
r.rho = rho;
r.pseudo = stage2.pseudo;
if verbose
    fprintf('[%s | %s | seed %d]  NMI=%.4f ARI=%.4f ACC=%.4f Q=%.4f  Khat=%d (K=%d)\n', ...
        cfg.name, variant, seed, r.NMI, r.ARI, r.ACC, r.Q, r.Khat, K);
end

if computeSep && ~identityVariant
    r.sepAfter  = separability_metrics(Hf, allLabels);
    r.sepBefore = separability_metrics(Z0', allLabels);
end
if keepEmb
    r.Z0 = Z0; r.Hf = Hf;
end
end

function v = getf(s, f, d)
if isstruct(s) && isfield(s, f) && ~isempty(s.(f)), v = s.(f); else, v = d; end
end
