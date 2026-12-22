function dat_glm(work)
% Only generated BOLD volumes use scan_root. Keep the model in permanent work.
assert(strcmpi(spm('Ver'), 'SPM12'), 'Expected SPM12');
spm('defaults', 'FMRI');
spm_get_defaults('cmdline', true);
spm_jobman('initcfg');
manifest = jsondecode(fileread(fullfile(work, 'inputs.json')));
out = fullfile(work, 'glm');
mkdir(out);
spec.dir = {out};
spec.timing = struct('units','secs','RT',1.5,'fmri_t',16,'fmri_t0',8);
for s = 1:numel(manifest.runs)
    run = manifest.runs(s);
    fprintf('Session %d = %s run %d\n', s, char(manifest.bold_task), run.number);
    runDir = fullfile(manifest.scan_root, sprintf('run-%d', run.number));
    mkdir(runDir);
    raw = gunzip(run.bold, runDir);
    images = spm_vol(raw{1});
    assert(numel(images) == run.scans + 3, 'BOLD length changed after preflight');
    % Split the retained volumes, never overwriting the fMRIPrep inputs.
    scans = cell(run.scans,1);
    for i = 1:run.scans
        v = images(i+3);
        split = fullfile(runDir, sprintf('vol_%05d.nii',i));
        scans{i} = fullfile(runDir, sprintf('svol_%05d.nii',i));
        hdr = struct('fname',split,'dim',v.dim,'mat',v.mat,'dt',[16 0]);
        spm_write_vol(hdr, spm_read_vols(v));
        spm_smooth(split, scans{i}, [5 5 5]);
        delete(split);
    end
    delete(raw{1});
    spec.sess(s).scans = scans;
    names = fieldnames(run.events);
    k = 0;
    for j = 1:numel(names)
        event = run.events.(names{j});
        if isempty(event.onset), continue; end
        k = k + 1;
        spec.sess(s).cond(k).name = names{j};
        spec.sess(s).cond(k).onset = event.onset(:);
        spec.sess(s).cond(k).duration = event.duration(:);
        spec.sess(s).cond(k).tmod = 0;
        spec.sess(s).cond(k).pmod = struct('name',{},'param',{},'poly',{});
        spec.sess(s).cond(k).orth = 1;
    end
    spec.sess(s).multi = {''};
    spec.sess(s).regress = struct('name',{},'val',{});
    spec.sess(s).multi_reg = {run.confounds};
    spec.sess(s).hpf = 128;
end
spec.fact = struct('name',{},'levels',{});
spec.bases.hrf.derivs = [0 0];
spec.volt = 1;
spec.global = 'None';
spec.mthresh = 0.8;
spec.mask = {''};
spec.cvi = 'AR(1)';
batch{1}.spm.stats.fmri_spec = spec;
spm_jobman('run', batch);
estimate{1}.spm.stats.fmri_est.spmmat = {fullfile(out,'SPM.mat')};
estimate{1}.spm.stats.fmri_est.write_residuals = 0;
estimate{1}.spm.stats.fmri_est.method.Classical = 1;
spm_jobman('run', estimate);
load(fullfile(out,'SPM.mat'), 'SPM');
assert(numel(SPM.Sess) == numel(manifest.runs) && SPM.xX.erdf > 0, 'Invalid task GLM');
for s = 1:numel(SPM.Sess)
    assert(isequal(size(SPM.Sess(s).C.C), [manifest.runs(s).scans 26]), ...
        'Unexpected confounds for session %d',s);
end
end
