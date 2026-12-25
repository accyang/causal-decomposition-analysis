function results = cd_run_examples(makeFigures)
%CD_RUN_EXAMPLES  The three predator-prey examples of the paper at their published settings.
%
%   cd_run_examples          prints the causal matrix of each example
%   cd_run_examples(true)    also draws the paired IMFs (plot_pairedimfs)
%   results = cd_run_examples(...) returns the causal matrices in a struct
%
%   The predator is series 1, as in the paper:
%       Didinium -> Paramecium     rnoise 0.35, IMF 2   (Fig. 1f)
%       wolf -> moose              rnoise 0.30, IMF 3   (Fig. 4b)
%       lynx -> hare               rnoise 0.30, IMF 2   (Fig. 4c)
%   with 1000 ensemble members. The same script in Python is
%   python/examples/run_examples.py; both print the same numbers.
%
%   See also CAUSAL_DECOMPOSITION, CD_DIRECTION, PLOT_PAIREDIMFS, CD_VERIFY.

%   Causal decomposition analysis 2.0.

if nargin < 1 || isempty(makeFigures)
    makeFigures = false;
end
here = fileparts(mfilename('fullpath'));
E = load(fullfile(here, 'ecosystem_data.mat'));
cases = { ...
    'DIDI', 'PARA',  'time_DIDIPARA',  0.35, 2, 'Didinium (predator) -> Paramecium (prey), Fig. 1f'; ...
    'wolf', 'moose', 'time_WolfMoose', 0.30, 3, 'wolf -> moose, Isle Royale, Fig. 4b'; ...
    'lynx', 'hare',  'year_LynxHare',  0.30, 2, 'lynx -> hare, Hudson Bay, Fig. 4c'};
savedRng = rng;
results = struct();
for c = 1:size(cases, 1)
    a = cases{c, 1};  b = cases{c, 2};  r = cases{c, 4};  k = cases{c, 5};
    s1 = double(E.(a));  s2 = double(E.(b));
    t0 = tic;
    cm = causal_decomposition(s1, s2, r, 1000);
    fprintf('\n%s\n  n = %d, rnoise = %g, nensemble = 1000   [%.1f s]\n', cases{c, 6}, numel(s1), r, toc(t0));
    cd_direction(cm);
    fprintf('  paper''s IMF %d: rel(%s->%s) = %.4f\n', k, a, b, cm(k, 1));
    results.([a '_' b]) = cm;
    if makeFigures
        figure('Name', cases{c, 6});
        plot_pairedimfs(double(E.(cases{c, 3})), s1, s2, r, 1000, []);
    end
end
try                               % eemd.m leaves rand/randn in legacy mode
    rng(savedRng);
catch
    rng('default');
end
if nargout == 0
    clear results
end
end
