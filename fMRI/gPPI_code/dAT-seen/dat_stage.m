function dat_stage
% Called in a fresh headless process. Do not combine SPM8 and SPM12 paths.
stage = getenv('DAT_STAGE');
work = getenv('DAT_WORK');
fprintf('MATLAB %s, stage %s\n',version,stage);
if strcmp(stage,'glm')
    root = getenv('SPM12_DIR');
else
    assert(ismember(stage,{'FFA','LOC'}),'Unknown stage');
    root = getenv('SPM8_DIR');
end
addpath(root);
assert(strcmp(which('spm'),fullfile(root,'spm.m')), 'Wrong SPM path: %s',which('spm'));
[ver,rev] = spm('Ver');
fprintf('%s %s: %s\n',ver,rev,which('spm'));
if strcmp(stage,'glm')
    dat_glm(work);
else
    toolbox = getenv('PPPI_DIR');
    addpath(toolbox);
    addpath(fullfile(toolbox,'PPPIv13'));
    assert(strcmp(which('PPPI'),fullfile(toolbox,'PPPIv13','PPPI.m')), 'Missing PPPIv13');
    assert(strcmp(which('createVec'),fullfile(toolbox,'createVec.m')) && ...
           strcmp(which('defContrasts'),fullfile(toolbox,'defContrasts.m')), ...
           'Wrong PPPI helper path');
    fprintf('PPPI: %s\ncontains: %s\n',which('PPPI'),which('contains'));
    dat_pppi(work,stage);
end
end
