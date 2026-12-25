function info = cd_setup(varargin)
%CD_SETUP  Put the causal decomposition toolbox on the MATLAB path.
%
%   cd_setup              add the toolbox for this session and report what was found
%   cd_setup('save')      also save the path for future sessions
%   cd_setup('quiet')     no printed report
%   cd_setup('plain')     use the plain-MATLAB sifter even where a compiled one exists
%   info = cd_setup(...)  return what every name resolved to
%
%   Run it once from anywhere:
%       run('<path to the repository>/matlab/cd_setup.m')
%
%   What it does
%   * adds matlab/, matlab/eemd/, matlab/tools/ and ortho_and_sparability_tests/;
%   * if the compiled sifter (eemd/emd.<mexext>) does not exist for this
%     platform, adds matlab_fallback/emd/, whose emd.m calls CD_EMD - the same
%     decomposition in plain MATLAB, slower, identical output;
%   * if hilbert (Signal Processing Toolbox), corr (Statistics and Machine
%     Learning Toolbox) or rms is not installed, adds a stand-in for it from
%     matlab_fallback/ at the END of the path, so an installed toolbox
%     always wins;
%   * removes stand-ins that are on the path but not needed (for example
%     after the whole repository was added with its subfolders);
%   * checks that causal_decomposition, eemd and emd resolve to this toolbox
%     and warns when another copy on the path shadows them.
%
%   See also CD_VERIFY, CD_RUN_EXAMPLES, CAUSAL_DECOMPOSITION, CD_EMD.

%   Causal decomposition analysis 2.0.

opts = lower(cellfun(@char, varargin, 'UniformOutput', false));
bad = setdiff(opts, {'save', 'quiet', 'plain'});
if ~isempty(bad)
    error('causaldecomp:setup:option', 'Unknown option ''%s''. Use ''save'', ''quiet'' or ''plain''.', bad{1});
end
quiet = any(strcmp(opts, 'quiet'));
plain = any(strcmp(opts, 'plain'));

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
fb   = fullfile(root, 'matlab_fallback');

% remove the stand-in folders; the ones that are needed are added again below
w = warning('off', 'MATLAB:rmpath:DirNotFound');
rmpath(fullfile(fb, 'emd'), fullfile(fb, 'hilbert'), fullfile(fb, 'corr'), fullfile(fb, 'rms'));
warning(w);

sel = fullfile(root, 'ortho_and_sparability_tests');
if exist(sel, 'dir')
    addpath(sel);
end
addpath(fullfile(here, 'tools'));
addpath(fullfile(here, 'eemd'));
addpath(here);

% the sifter
hasMex = exist(fullfile(here, 'eemd', ['emd.' mexext]), 'file') ~= 0;
if plain || ~hasMex
    addpath(fullfile(fb, 'emd'));               % on top: before eemd/ and before any toolbox emd
    sifter = 'plain MATLAB (cd_emd)';
else
    sifter = ['compiled (emd.' mexext ')'];
end

% stand-ins for toolbox functions, only when the toolbox is absent
standins = {};
names = {'hilbert', 'corr', 'rms'};
for i = 1:numel(names)
    if isempty(which(names{i}))
        addpath(fullfile(fb, names{i}), '-end');
        standins{end+1} = names{i};             %#ok<AGROW>
    end
end

if any(strcmp(opts, 'save'))
    status = savepath;
    if status ~= 0
        warning('causaldecomp:setup:savepath', ...
            'The path could not be saved (no write permission to pathdef.m). It is set for this session.');
    end
end

% what resolved to what
check = {'causal_decomposition', 'eemd', 'emd', 'phasefcimf', 'pscoherence', 'nvar', ...
         'check_separability', 'check_ortho', 'check_IMF_separability', 'ratio1', ...
         'hilbert', 'corr', 'rms'};
info = struct('root', root, 'sifter', sifter, 'standins', {standins}, 'resolved', struct());
for i = 1:numel(check)
    info.resolved.(check{i}) = which(check{i});
end

% shadowing: the core functions must come from this toolbox
core = {'causal_decomposition', 'eemd', 'emd', 'phasefcimf', 'pscoherence', 'nvar'};
shadowed = {};
for i = 1:numel(core)
    p = info.resolved.(core{i});
    if ~strncmpi(p, here, numel(here))
        shadowed{end+1} = core{i};              %#ok<AGROW>
        warning('causaldecomp:setup:shadowed', ...
            '%s resolves to %s, not to this toolbox. Remove that folder from the path or run cd_setup last.', ...
            core{i}, p);
    end
end
info.shadowed = shadowed;

if ~quiet
    fprintf('Causal decomposition analysis 2.0\n');
    fprintf('  toolbox   %s\n', here);
    fprintf('  sifter    %s\n', sifter);
    if isempty(standins)
        fprintf('  hilbert, corr, rms: installed versions are used\n');
    else
        fprintf('  stand-ins added for: %s\n', strjoin(standins, ', '));
    end
    if isempty(shadowed)
        fprintf('  Ready. Try cd_run_examples, or cd_verify(''quick'') to check this installation.\n');
    end
end
if nargout == 0
    clear info
end
end
