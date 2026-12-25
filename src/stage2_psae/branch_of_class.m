function b = branch_of_class(c, B)
% BRANCH_OF_CLASS  Community-to-branch assignment pi(c) = ((c-1) mod B) + 1.
%   c may be a vector of class ids (1..K); entries <= 0 map to 0 (no branch).
b = mod(c - 1, B) + 1;
b(c <= 0) = 0;
end
