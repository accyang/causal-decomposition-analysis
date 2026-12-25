function out = cd_python(fname, varargin)
%CD_PYTHON  Run the Python implementation (causaldecomp) from MATLAB.
%
%   cm   = cd_python('causal_decomposition', s1, s2, rnoise, nensemble)
%   imfs = cd_python('eemd', y, rnoise, nensemble)     numImf-by-n, as eemd.m returns
%   modes = cd_python('emd', y)                        n-by-numImf, as the compiled emd returns
%   v    = cd_python('version')
%
%   The repository holds the method twice: in MATLAB (this folder) and in
%   Python (python/causaldecomp). CD_PYTHON calls the Python functions of the
%   same names through MATLAB's Python interface and returns MATLAB arrays.
%   Use it to compare the two implementations in one session, or to get the
%   speed of the Python engine on a platform that has no compiled sifter.
%
%   Requirements: a Python that MATLAB supports (see "pyenv") with numpy,
%   scipy and, for speed, numba. The package is taken from the Python
%   environment if it is installed there (pip install ./python), otherwise
%   from the python folder of this repository.
%
%   Example
%       load ecosystem_data
%       a = causal_decomposition(DIDI, PARA, 0.35, 1000);                % MATLAB
%       b = cd_python('causal_decomposition', DIDI, PARA, 0.35, 1000);   % Python
%       max(abs(a(:) - b(:)))                                            % about 1e-15
%
%   See also CAUSAL_DECOMPOSITION, EEMD, CD_VERIFY, PYENV.

%   Causal decomposition analysis 2.0.

m = pythonModule();
vec = @(x) py.numpy.array(reshape(double(x), 1, []));
switch lower(fname)
    case 'causal_decomposition'
        if numel(varargin) ~= 4
            error('causaldecomp:python:args', 'Use cd_python(''causal_decomposition'', s1, s2, rnoise, nensemble).');
        end
        out = double(m.causal_decomposition(vec(varargin{1}), vec(varargin{2}), ...
                                            double(varargin{3}), int32(varargin{4})));
    case 'eemd'
        if numel(varargin) ~= 3
            error('causaldecomp:python:args', 'Use cd_python(''eemd'', y, rnoise, nensemble).');
        end
        out = double(m.eemd(vec(varargin{1}), double(varargin{2}), int32(varargin{3})));
    case 'emd'
        if numel(varargin) ~= 1
            error('causaldecomp:python:args', 'Use cd_python(''emd'', y).');
        end
        out = double(m.emd(vec(varargin{1})));
    case 'version'
        out = char(py.getattr(m, '__version__'));
    otherwise
        error('causaldecomp:python:name', ...
            'Unknown function ''%s''. Use ''causal_decomposition'', ''eemd'', ''emd'' or ''version''.', fname);
end
end


function m = pythonModule()
persistent module
if ~isempty(module)
    m = module;
    return
end
try
    module = py.importlib.import_module('causaldecomp');
catch
    here  = fileparts(mfilename('fullpath'));
    pydir = fullfile(fileparts(here), 'python');
    if ~exist(fullfile(pydir, 'causaldecomp'), 'dir')
        error('causaldecomp:python:notFound', ...
            ['The Python package causaldecomp is not installed in MATLAB''s Python (see pyenv) ' ...
             'and the folder %s does not exist. Install it with: pip install ./python'], pydir);
    end
    if count(py.sys.path, pydir) == 0
        insert(py.sys.path, int32(0), pydir);
    end
    try
        module = py.importlib.import_module('causaldecomp');
    catch err
        error('causaldecomp:python:import', ...
            ['The Python package could not be imported. MATLAB''s Python needs numpy and scipy ' ...
             '(and numba for speed): pip install numpy scipy numba\nPython said: %s'], err.message);
    end
end
m = module;
end
