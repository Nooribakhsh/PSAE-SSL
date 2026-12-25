function model = psae_init(inputDim, branchLatentSizes, fusionDim, numClasses, outputActivation)
% PSAE_INIT  Parallel stacked autoencoder: B independent encoder-decoder
%            branches, one fusion layer on the concatenated branch codes and
%            one linear classifier with K outputs on the fused code.
%
%   All branches receive the same input (no feature masks, no attention).
%   Branch specialization is defined only by the community-to-branch map
%        pi(c) = mod(c - 1, B) + 1          (see BRANCH_OF_CLASS)
%   which is used to route the supervised and separation gradients during
%   fine-tuning. No weights are shared between branches, the decoder mirrors
%   the encoder, and no batch / layer normalization is used.

B = numel(branchLatentSizes);
model.B = B;
model.inputDim = inputDim;
model.fusionDim = fusionDim;
model.numClasses = numClasses;

model.branches = cell(B, 1);
totalLatent = 0;
for b = 1:B
    sizes = [inputDim, branchLatentSizes{b}];
    model.branches{b} = init_branch(sizes, outputActivation);
    totalLatent = totalLatent + sizes(end);
end

model.fusion.W = init_he(fusionDim, totalLatent);
model.fusion.b = zeros(fusionDim, 1);
model.fusion.activation = 'relu';

model.clf.W = init_he(numClasses, fusionDim);
model.clf.b = zeros(numClasses, 1);
end
