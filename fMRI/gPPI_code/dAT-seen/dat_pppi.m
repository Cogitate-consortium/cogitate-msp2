function dat_pppi(work, seed)
% Run one seed in a clean SPM8 process, after the SPM12 task GLM.
assert(strcmpi(spm('Ver'),'SPM8'), 'Expected SPM8');
spm('defaults','FMRI');
spm_get_defaults('cmdline',true);
m = jsondecode(fileread(fullfile(work,'inputs.json')));
dest = fullfile(work,seed);
P.subject = m.subject;
P.directory = fullfile(work,'glm');
P.Region = [seed '_gPPI_300'];
P.GroupDir = fullfile(dest,'toolbox_exports');
mkdir(P.GroupDir);
P.VOI = fullfile(dest,'seed.nii');  % 3D working copy prepared by pipeline.py
task = load(fullfile(P.directory,'SPM.mat'),'SPM');
cd(P.directory);
mask = spm_read_vols(spm_vol(task.SPM.VM.fname));
overlap = nnz(mask > 0 & spm_read_vols(spm_vol(P.VOI)) > 0);
fprintf('%s: %d voxels in first-level mask\n',seed,overlap);
if overlap == 0
    qc.exclusion = 'No seed voxels survive first-level masking';
    write_qc(dest, qc, overlap, m);
    return
end

% Use the union of observed tasks. PPPI's first flag is NOT a condition.
tasks = {};
perSession = cell(1,numel(task.SPM.Sess));
for s = 1:numel(perSession)
    U = task.SPM.Sess(s).U;
    perSession{s} = arrayfun(@(u) u.name{1},U,'UniformOutput',false);
    ev = m.runs(s).events;
    expected = fieldnames(ev);
    expected = expected(cellfun(@(t) ~isempty(ev.(t).onset),expected));
    assert(isequal(sort(perSession{s}(:)),sort(expected(:))), ...
           'Task GLM condition mismatch in session %d',s);
    tasks = union(tasks,perSession{s},'stable');
end
flag = '1';
if any(cellfun(@numel,perSession) < numel(tasks)), flag = '0'; end
P.Tasks = [{flag} reshape(tasks,1,[])];
P.Estimate = 1;
P.contrast = 0;
P.extract = 'eig';
P.Weights = [];
P.analysis = 'psy';
P.method = 'cond';
P.CompContrasts = 1;
P.Weighted = 0;
P.equalroi = 0;
P.FLmask = 1;
face = 'probedSeenFace';
object = 'probedSeenObject';
labels = {'face','object','face-object'};
left = {face,object,face};
right = {'none','none',object};
for i = 1:3
    P.Contrasts(i).name = labels{i};
    P.Contrasts(i).left = left(i);
    P.Contrasts(i).right = right(i);
    P.Contrasts(i).STAT = 'T';
    P.Contrasts(i).Weighted = 0;
    P.Contrasts(i).MinEvents = 5;
end
save(fullfile(dest,'requested.mat'),'P');
PPPI(P);

% A return from PPPI alone is not a success signal. Inspect the saved
% gPPI design and its actual contrast images, never the task SPM.xCon.
model = fullfile(P.directory,['PPI_' P.Region]);
fit = load(fullfile(model,'SPM.mat'),'SPM');
qc = dat_check_fit(fit.SPM, perSession, model);
if ~isfield(qc,'face_object') && strcmp(qc.skipped.face_object,'Non-estimable contrast')
    qc.exclusion = 'Non-estimable seen-face minus seen-object contrast';
end
write_qc(dest, qc, overlap, m);
end

function write_qc(dest, qc, overlap, m)
qc.overlap = overlap;
qc.runs = [m.runs.number];
fid = fopen(fullfile(dest,'qc.json'),'w');
assert(fid >= 0,'Cannot write seed QC');
closer = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(qc));
end
