function out = cd_choose_noise_level(s1, s2, sepMax, leakMax)
%CD_CHOOSE_NOISE_LEVEL  The paper's rule for the ensemble-EMD noise level.
%
%   out = cd_choose_noise_level(s1, s2) computes, for noise levels
%   0.05:0.05:1 with 1000 ensemble members, the separability of the IMFs
%   (check_separability: root-mean-square pairwise correlation) and their
%   non-orthogonal leakage (check_ortho), and returns the level with the
%   smallest separability among the levels where both are below 0.05. When
%   no level qualifies it returns the level of smallest separability and
%   sets out.qualifies to false.
%
%   out = cd_choose_noise_level(s1, s2, sepMax, leakMax) uses other
%   thresholds than 0.05.
%
%   out.rnoise         the chosen noise level
%   out.separability   separability at that level (product of the two series' values)
%   out.leakage        leakage at that level (product of the two series' values)
%   out.qualifies      true when both are below their thresholds
%   out.grid, out.sep, out.leak   the two curves
%
%   Example
%       load ecosystem_data
%       r = cd_choose_noise_level(DIDI, PARA);
%       cm = causal_decomposition(DIDI, PARA, r.rnoise, 1000);
%
%   The rule is the guideline given in the Methods of the paper. The paper's
%   own examples use 0.35 (Didinium, Paramecium) and 0.30 (wolf, moose; lynx,
%   hare). This function applies the stated rule; it does not reproduce
%   those choices. The Python equivalent is causaldecomp.choose_noise_level.
%
%   See also CHECK_SEPARABILITY, CHECK_ORTHO, CAUSAL_DECOMPOSITION.

%   Causal decomposition analysis 2.0.

if nargin < 3 || isempty(sepMax),  sepMax  = 0.05; end
if nargin < 4 || isempty(leakMax), leakMax = 0.05; end
[g, sep]   = check_separability(s1, s2);
[g2, leak] = check_ortho(s1, s2);
if ~isequal(g, g2)
    error('causaldecomp:choose:grid', 'check_separability and check_ortho returned different noise grids.');
end
okLevels = sep < sepMax & leak < leakMax;
if any(okLevels)
    v = sep;
    v(~okLevels) = Inf;
    [~, i] = min(v);
else
    [~, i] = min(sep);
end
out = struct('rnoise', g(i), 'separability', sep(i), 'leakage', leak(i), ...
             'qualifies', any(okLevels), 'grid', g, 'sep', sep, 'leak', leak);
end
