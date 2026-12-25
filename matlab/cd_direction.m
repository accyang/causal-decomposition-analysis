function T = cd_direction(causal_matrix, floorValue)
%CD_DIRECTION  Read a causal matrix the way the paper does.
%
%   T = cd_direction(causal_matrix) returns a table with one row per paired
%   IMF: the relative and absolute causal strengths and a reading,
%
%       '1 -> 2'                relative strength 1->2 above 0.5
%       '2 -> 1'                relative strength 1->2 below 0.5
%       'none / no difference'  0.5, or both absolute strengths below 0.05
%
%   cd_direction(causal_matrix) without an output prints the table.
%   cd_direction(causal_matrix, floorValue) uses another floor than 0.05 for
%   the label (the floor inside causal_decomposition.m is not changed).
%
%   The paper reads 0.5 as "no causality detected or no difference", and
%   values approaching 1 or 0 as a differential influence from series 1 or
%   from series 2. When both absolute strengths at an IMF are below 0.05,
%   causal_decomposition.m sends both relative strengths towards 0.5; such
%   rows are marked "floored".
%
%   Example
%       load ecosystem_data
%       cm = causal_decomposition(DIDI, PARA, 0.35, 1000);
%       cd_direction(cm)
%
%   The Python equivalent is causaldecomp.direction.
%
%   See also CAUSAL_DECOMPOSITION, CD_RUN_EXAMPLES.

%   Causal decomposition analysis 2.0.

if nargin < 2 || isempty(floorValue)
    floorValue = 0.05;
end
if size(causal_matrix, 2) ~= 4
    error('causaldecomp:direction:size', 'The causal matrix must have four columns.');
end
k = size(causal_matrix, 1);
imf     = (1:k)';
rel12   = causal_matrix(:, 1);
rel21   = causal_matrix(:, 2);
abs12   = causal_matrix(:, 3);
abs21   = causal_matrix(:, 4);
floored = abs12 < floorValue & abs21 < floorValue;
reading = cell(k, 1);
for i = 1:k
    if floored(i) || abs(rel12(i) - 0.5) < 1e-12
        reading{i} = 'none / no difference';
    elseif rel12(i) > 0.5
        reading{i} = '1 -> 2';
    else
        reading{i} = '2 -> 1';
    end
end
T = table(imf, rel12, rel21, abs12, abs21, floored, reading);
if nargout == 0
    fprintf('  IMF   rel(1->2)  rel(2->1)  abs(1->2)  abs(2->1)  reading\n');
    for i = 1:k
        fprintf('  %3d   %8.4f   %8.4f   %8.4f   %8.4f  %s\n', i, rel12(i), rel21(i), abs12(i), abs21(i), reading{i});
    end
    clear T
end
end
