function losses = compute_losses(out, X, labels, labeledIdx, classIdxCellForSep, lambda, margin)
% COMPUTE_LOSSES  Evaluate the PSAE training objective (Equation eq_tot):
%   L = lambda_rec*L_rec + lambda_sup*L_sup + lambda_sep*L_sep.
%
%   labels     : vector indexed by node (class ids 1..K), only read at labeledIdx
%   labeledIdx : nodes entering L_sup (training labeled nodes, or the
%                validation nodes when the validation loss is evaluated)
%   classIdxCellForSep : classIdxCellForSep{k} = nodes of class k in L u P

N = out.N;
diffX = out.Xhat - X;
Lrec = sum(diffX(:) .^ 2) / max(N, 1);                       % Equation eq_rec

if isempty(labeledIdx) || lambda.sup == 0
    Lsup = 0;
else
    K = size(out.probs, 1);
    nl = numel(labeledIdx);
    lab = labels(labeledIdx);
    lin = sub2ind([K, nl], lab(:)', 1:nl);
    pm = out.probs(:, labeledIdx);
    Lsup = -sum(log(max(pm(lin), 1e-10))) / nl;              % Equation eq_sup
end

if lambda.sep == 0
    Lsep = 0;
else
    Lsep = separation_loss_and_grad(out.Hf, classIdxCellForSep, margin);   % Equation eq_sep
end
Ltotal = lambda.rec * Lrec + lambda.sup * Lsup + lambda.sep * Lsep;
losses = struct('rec', Lrec, 'sup', Lsup, 'sep', Lsep, 'total', Ltotal);
end
