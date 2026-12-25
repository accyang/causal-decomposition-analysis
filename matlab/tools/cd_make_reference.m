function cd_make_reference(inputFile, outputFile)
%CD_MAKE_REFERENCE  Rebuild the reference outputs that both languages are verified against.
%
%   cd_make_reference(inputFile, outputFile)
%
%   Reads the test series from an existing reference file, recomputes every
%   output with the published MATLAB code (causal_decomposition.m, eemd.m,
%   the compiled emd, check_separability.m, check_ortho.m,
%   check_IMF_separability.m) and writes a new reference file. cd_verify
%   (MATLAB) and "python -m causaldecomp --verify" (Python) both read that
%   file, so one MATLAB run is the standard for the two implementations.
%
%   Run this on a platform that has the compiled emd for it. The shipped
%   file was made with MATLAB R2026a on 64-bit Windows.
%
%   inputFile   default: the shipped reference
%               (python/causaldecomp/fixtures/matlab_reference.mat)
%   outputFile  default: matlab_reference_new.mat in the current folder
%
%   See also CD_VERIFY, CD_SETUP.

%   Causal decomposition analysis 2.0.

here = fileparts(mfilename('fullpath'));
root = fileparts(fileparts(here));
if nargin < 1 || isempty(inputFile)
    inputFile = fullfile(root, 'python', 'causaldecomp', 'fixtures', 'matlab_reference.mat');
end
if nargin < 2 || isempty(outputFile)
    outputFile = fullfile(pwd, 'matlab_reference_new.mat');
end

w = which('emd');
[~, ~, ext] = fileparts(w);
if ~strncmp(ext, '.mex', 4)
    error('causaldecomp:reference:noMex', ...
        ['emd resolves to %s. The reference must be made with the compiled ' ...
         'emd of the published toolbox; run cd_setup on a platform that has it.'], w);
end

In = load(inputFile);
R = struct();
R.format_version  = 2;
R.code            = 'causal-decomposition-analysis v1.0 (causal_decomposition_20180901.zip), selection functions from ortho_and_sparability_tests';
R.matlab_version  = version;
R.matlab_computer = computer;
R.created         = char(datetime('now', 'Format', 'yyyy-MM-dd'));
R.rnoise          = 0.35;
R.nensemble       = 1000;
R.single_names    = In.single_names(:);
R.pair_names      = In.pair_names(:);
rn = R.rnoise; ne = R.nensemble;

% the noise eemd.m adds: the legacy generator it selects, first 20000 draws
saved = rng;
rand('seed', 1); randn('seed', 1);                                  %#ok<RAND>
R.noise_first_20000 = randn(1, 20000)';
rng(saved);

% single series: plain EMD and ensemble EMD
for i = 1:numel(R.single_names)
    nm = R.single_names{i};
    x  = In.(['x_' nm]);  x = x(:);
    R.(['x_' nm])    = x;
    R.(['EMD_' nm])  = emd(x', 1, 2, fix(log2(numel(x))), 10);
    R.(['EEMD_' nm]) = eemd(x, rn, ne, 0);
    fprintf('single %-10s n = %d\n', nm, numel(x));
end

% pairs: causal matrix, and the phase coherence and variances behind it
for i = 1:numel(R.pair_names)
    nm = R.pair_names{i};
    a  = In.(['a_' nm]);  a = a(:);
    b  = In.(['b_' nm]);  b = b(:);
    s1 = a - mean(a);  s1 = s1 / std(s1);
    s2 = b - mean(b);  s2 = s2 / std(s2);
    imfs1 = eemd(s1, rn, ne, 0)';
    imfs2 = eemd(s2, rn, ne, 0)';
    [ps, pd] = phasefcimf(imfs1, imfs2);
    R.(['a_' nm])  = a;
    R.(['b_' nm])  = b;
    R.(['PS_' nm]) = ps;
    R.(['PD_' nm]) = pd;
    R.(['V1_' nm]) = nvar(imfs1)';
    R.(['V2_' nm]) = nvar(imfs2)';
    R.(['CM_' nm]) = causal_decomposition(a, b, rn, ne);
    fprintf('pair   %-10s n = %d\n', nm, numel(a));
end

% the three predator-prey pairs of the paper at their published noise levels
E = load(fullfile(root, 'matlab', 'ecosystem_data.mat'));
R.example_names  = {'DIDIPARA'; 'wolf_moose'; 'lynx_hare'};
R.example_first  = {'DIDI'; 'wolf'; 'lynx'};
R.example_second = {'PARA'; 'moose'; 'hare'};
R.example_rnoise = [0.35; 0.30; 0.30];
for i = 1:3
    nm = R.example_names{i};
    s1 = double(E.(R.example_first{i}));
    s2 = double(E.(R.example_second{i}));
    R.(['EX1_' nm])  = s1(:);
    R.(['EX2_' nm])  = s2(:);
    R.(['EXCM_' nm]) = causal_decomposition(s1, s2, R.example_rnoise(i), ne);
    [g, sep] = check_separability(s1, s2);
    [g2, ort] = check_ortho(s1, s2);
    R.(['SEP_rnoise_' nm]) = g;
    R.(['SEP_' nm])        = sep;
    R.(['ORT_rnoise_' nm]) = g2;
    R.(['ORT_' nm])        = ort;
    R.(['ISEP_' nm])       = [check_IMF_separability(s1, R.example_rnoise(i), ne); ...
                              check_IMF_separability(s2, R.example_rnoise(i), ne)];
    fprintf('example %-10s done\n', nm);
end

% the IMFs of the Didinium series stored with the original analysis in 2014
if isfield(In, 'didi_imfs1_stored_2014')
    R.didi_imfs1_stored_2014 = In.didi_imfs1_stored_2014;
end

save(outputFile, '-struct', 'R', '-v7');
fprintf('reference written: %s\n', outputFile);
end
