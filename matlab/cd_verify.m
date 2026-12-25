function ok = cd_verify(varargin)
%CD_VERIFY  Check this MATLAB installation against the reference outputs.
%
%   cd_verify                    full check (about half a minute with the compiled
%                                sifter, about ten minutes with the plain-MATLAB one)
%   cd_verify('quick')           the three predator-prey pairs and one 190-point series
%   cd_verify(..., 'reference', file)   use another reference file
%   ok = cd_verify(...)          true when nothing differs beyond rounding
%
%   The reference file was written by MATLAB R2026a on 64-bit Windows with
%   the published code (causal_decomposition.m, eemd.m, the compiled emd,
%   check_separability.m, check_ortho.m, check_IMF_separability.m). The
%   Python package of this repository is checked against the SAME file
%   ("python -m causaldecomp --verify"), so the two languages share one
%   standard. Rebuild the file with cd_make_reference.
%
%   What is compared
%     noise      the first 20000 normals of the generator eemd.m selects
%     cd_emd     the plain-MATLAB sifter, on every test series
%     emd        the sifter on the path (compiled, or the plain one)
%     eemd       every ensemble mode at rnoise 0.35, 1000 members
%     pairs      phase coherence, normalised variances, causal matrix
%     examples   the paper's three pairs at their published noise levels
%     selection  check_separability, check_ortho, check_IMF_separability
%
%   Reading the result. "identical" means every number equals the reference
%   to the last bit; expect that on the platform and MATLAB release the
%   reference was made with. Another release may sum or transform in a
%   different order; the modes then agree to rounding (about 1e-15), except
%   that a record of even length can show a visible difference in its
%   slowest modes: those hinge on a tie between two centre samples that
%   rounding decides.
%
%   See also CD_SETUP, CD_MAKE_REFERENCE, CD_EMD, CD_RUN_EXAMPLES.

%   Causal decomposition analysis 2.0.

quick = false;
here  = fileparts(mfilename('fullpath'));
ref   = fullfile(fileparts(here), 'python', 'causaldecomp', 'fixtures', 'matlab_reference.mat');
i = 1;
while i <= numel(varargin)
    a = varargin{i};
    if ischar(a) && strcmpi(a, 'quick')
        quick = true;
    elseif ischar(a) && strcmpi(a, 'reference') && i < numel(varargin)
        ref = varargin{i+1};
        i = i + 1;
    else
        error('causaldecomp:verify:option', 'Unknown option. Use ''quick'' or ''reference'', file.');
    end
    i = i + 1;
end
if ~exist(ref, 'file')
    error('causaldecomp:verify:noReference', ...
        ['Reference file not found:\n  %s\nIt ships in python/causaldecomp/fixtures/ of the repository. ' ...
         'Keep the matlab and python folders side by side, or pass ''reference'', file.'], ref);
end
if isempty(which('causal_decomposition')) || isempty(which('eemd'))
    error('causaldecomp:verify:path', 'The toolbox is not on the path. Run cd_setup first.');
end

R  = load(ref);
rn = R.rnoise;
ne = R.nensemble;
names = R.single_names(:)';
pairs = R.pair_names(:)';
if quick
    names = intersect(names, {'didi','para','wolf','moose','lynx','hare','ar190a_x'}, 'stable');
    pairs = intersect(pairs, {'DIDIPARA','wolf_moose','lynx_hare'}, 'stable');
end
TOL = 1e-10;                 % far above rounding, far below any real change
worst = 0;                   % largest difference in anything that should be identical
worstRounded = 0;            % largest difference in the phase layer and the curves
t0 = tic;
savedRng = rng;
restoreRng = onCleanup(@() putBack(savedRng));   % eemd.m leaves the generator in legacy mode

w = which('emd');
[~, ~, ext] = fileparts(w);
if strncmp(ext, '.mex', 4)
    sifter = ['compiled (emd' ext ')'];
else
    sifter = 'plain MATLAB (cd_emd)';
end
fprintf('Causal decomposition analysis 2.0 - verification against the reference outputs\n');
fprintf('  reference: MATLAB %s on %s, written %s\n', R.matlab_version, R.matlab_computer, R.created);
fprintf('  here:      MATLAB %s on %s; sifter %s\n', version, computer, sifter);
fprintf('  configuration rnoise %g, nensemble %d\n', rn, ne);

% the noise
rand('seed', 1); randn('seed', 1);                                  %#ok<RAND>
z = randn(1, numel(R.noise_first_20000))';
d = max(abs(z - R.noise_first_20000));
worst = max(worst, d);
fprintf('  [%s] noise randn(''seed'',1), %d draws: %s\n', flag(d == 0, false), numel(z), wordFor(d));

% single series
for i = 1:numel(names)
    nm = names{i};
    x  = R.(['x_' nm]);
    k  = fix(log2(numel(x)));
    d0 = maxdiff(cd_emd(x', 1, 2, k, 10), R.(['EMD_' nm]));
    d1 = maxdiff(emd(x', 1, 2, k, 10),    R.(['EMD_' nm]));
    d2 = maxdiff(eemd(x, rn, ne, 0),      R.(['EEMD_' nm]));
    worst = max([worst d0 d1 d2]);
    fprintf('  [%s] %-10s n=%4d  cd_emd %.1e  emd %.1e  eemd %.1e\n', ...
        flag(max([d0 d1 d2]) == 0, max([d0 d1 d2]) <= TOL), nm, numel(x), d0, d1, d2);
end

% pairs
agree = 0; total = 0;
for i = 1:numel(pairs)
    nm = pairs{i};
    a  = R.(['a_' nm]);
    b  = R.(['b_' nm]);
    s1 = a - mean(a);  s1 = s1 / std(s1);
    s2 = b - mean(b);  s2 = s2 / std(s2);
    imfs1 = eemd(s1, rn, ne, 0)';
    imfs2 = eemd(s2, rn, ne, 0)';
    ps = phasefcimf(imfs1, imfs2);
    dv  = max(maxdiff(nvar(imfs1)', R.(['V1_' nm])), maxdiff(nvar(imfs2)', R.(['V2_' nm])));
    dps = maxdiff(ps, R.(['PS_' nm]));
    cm  = causal_decomposition(a, b, rn, ne);
    CM  = R.(['CM_' nm]);
    dcm = maxdiff(cm, CM);
    agree = agree + sum(sign(cm(:,1) - 0.5) == sign(CM(:,1) - 0.5));
    total = total + size(CM, 1);
    worst = max(worst, dv);
    worstRounded = max([worstRounded dps dcm]);
    fprintf('  [%s] pair %-11s variances %.1e  phase profile %.1e  causal matrix %.1e\n', ...
        flag(max([dv dps dcm]) == 0, max([dv dps dcm]) <= TOL), nm, dv, dps, dcm);
end

% the paper's examples at their published noise levels
ex = R.example_names(:)';
for i = 1:numel(ex)
    nm = ex{i};
    cm = causal_decomposition(R.(['EX1_' nm]), R.(['EX2_' nm]), R.example_rnoise(i), ne);
    CM = R.(['EXCM_' nm]);
    d  = maxdiff(cm, CM);
    agree = agree + sum(sign(cm(:,1) - 0.5) == sign(CM(:,1) - 0.5));
    total = total + size(CM, 1);
    worstRounded = max(worstRounded, d);
    fprintf('  [%s] paper example %-11s rnoise %.2f: causal matrix %.1e\n', ...
        flag(d == 0, d <= TOL), nm, R.example_rnoise(i), d);
end

% the selection functions
if ~quick && ~isempty(which('check_separability')) && ~isempty(which('check_ortho'))
    for i = 1:numel(ex)
        nm = ex{i};
        a  = R.(['EX1_' nm]);
        b  = R.(['EX2_' nm]);
        [g, sep]  = check_separability(a, b);
        [g2, ort] = check_ortho(a, b);
        isep = [check_IMF_separability(a, R.example_rnoise(i), ne); ...
                check_IMF_separability(b, R.example_rnoise(i), ne)];
        dg = max(maxdiff(g, R.(['SEP_rnoise_' nm])), maxdiff(g2, R.(['ORT_rnoise_' nm])));
        ds = maxdiff(sep, R.(['SEP_' nm]));
        dl = maxdiff(ort, R.(['ORT_' nm]));
        di = maxdiff(isep, R.(['ISEP_' nm]));
        worst = max(worst, dg);
        worstRounded = max([worstRounded ds dl di]);
        fprintf('  [%s] selection %-11s noise grid %.1e  separability %.1e  leakage %.1e  one series %.1e\n', ...
            flag(max([dg ds dl di]) == 0, max([dg ds dl di]) <= TOL), nm, dg, ds, dl, di);
    end
elseif ~quick
    fprintf('  [skip] selection curves: check_separability / check_ortho are not on the path\n');
end

fprintf('  direction agreement on the causal matrices: %d/%d IMFs   [%.0f s]\n', agree, total, toc(t0));
if worst == 0 && worstRounded == 0
    fprintf('RESULT: IDENTICAL to the reference, to the last bit.\n');
    ok = true;
elseif worst == 0 && worstRounded <= TOL
    fprintf('RESULT: IDENTICAL at the IMF level; what is computed after the modes agrees to rounding.\n');
    ok = true;
elseif max(worst, worstRounded) <= TOL
    fprintf(['RESULT: AGREES TO ROUNDING (largest difference %.1e). The modes are not identical to the\n' ...
             '        last bit on this MATLAB release or platform; see "help cd_verify".\n'], max(worst, worstRounded));
    ok = true;
else
    fprintf(['RESULT: MISMATCH (largest difference %.1e). Do not use this installation to reproduce\n' ...
             '        published numbers before finding out why; see "help cd_verify".\n'], max(worst, worstRounded));
    ok = false;
end
if nargout == 0
    clear ok
end
end


function putBack(s)
try
    rng(s);
catch
    rng('default');
end
end


function d = maxdiff(a, b)
if ~isequal(size(a), size(b))
    if numel(a) == numel(b)
        a = a(:);  b = b(:);
    else
        d = Inf;
        return
    end
end
d = max(abs(a(:) - b(:)));
if isempty(d)
    d = 0;
elseif isnan(d) || any(isnan(a(:)) ~= isnan(b(:)))
    d = Inf;
end
end


function s = flag(identical, rounded)
if identical
    s = 'OK';
elseif rounded
    s = 'ok';
else
    s = 'FAIL';
end
end


function s = wordFor(d)
if d == 0
    s = 'bit-identical';
else
    s = sprintf('DIFFERS (max %.1e)', d);
end
end
