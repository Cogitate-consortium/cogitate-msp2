function qc = dat_check_fit(SPM, perSession, model, face, object)
% Check PPPI's outputs by column identity, independently of contrast order.
% Condition names must not use qc.face / qc.object; those fields store contrasts.
qc.face_condition = face;
qc.object_condition = object;
X = full(SPM.xX.xKXs.X);
names = SPM.xX.name;
n = numel(perSession);
assert(all(isfinite(X(:))) && SPM.xX.erdf > 0 && numel(SPM.Sess) == n, ...
       'Invalid fitted design, sessions or error degrees of freedom');
qc.columns = names;
qc.rank = rank(X);
qc.erdf = SPM.xX.erdf;
project = pinv(X) * X;
targets = zeros(numel(names),2);
qc.nonestimable = {};
for s = 1:n
    prefix = sprintf('Sn(%d) ',s);
    seed = find(startsWith(names,prefix) & endsWith(names,'_seedtc'));
    assert(isscalar(seed) && std(X(SPM.Sess(s).row,seed)) > 0, ...
           'Missing or flat seed in session %d',s);
    for j = 1:numel(perSession{s})
        task = perSession{s}{j};
        col = find(strcmp(names,[prefix 'PPI_' task]));
        assert(isscalar(col),'Expected one interaction for %s in session %d',task,s);
        unit = zeros(numel(names),1);
        unit(col) = 1;
        if norm(project*unit-unit) > 1e-6
            qc.nonestimable{end+1} = names{col};
        end
        if strcmp(task,qc.face_condition), targets(col,1) = 1; end
        if strcmp(task,qc.object_condition), targets(col,2) = 1; end
    end
end
assert(all(sum(targets,1) == n),'Missing face or object PPI in a retained session');
expected = [targets targets(:,1)-targets(:,2)];
labels = {'face','object','face_object'};
assert(isfield(SPM,'xCon'),'PPPI did not finish computing contrasts');
for i = 1:3
    label = labels{i};
    want = expected(:,i);
    if norm(project*want-want) > 1e-6 * norm(want)
        qc.skipped.(label) = 'Non-estimable contrast';
        continue
    end
    % Require equally weighted included sessions and no non-PPI weights.
    for j = 1:numel(SPM.xCon)
        con = SPM.xCon(j);
        if ~strcmp(con.STAT,'T') || isempty(con.c), continue; end
        c = full(con.c(:));
        scale = max(abs(c));
        if ~isfinite(scale) || scale == 0 || norm(c/scale-want) > 1e-6, continue; end
        assert(~isfield(qc,label),'Duplicate PPPI contrast for %s',label);
        [~,file,ext] = fileparts(con.Vcon.fname);
        path = fullfile(model,[file ext]);
        assert(exist(path,'file') == 2,'Missing contrast image: %s',path);
        variance = full(c' * SPM.xX.Bcov * c);
        assert(isfinite(variance) && variance > 0,'Invalid contrast variance for %s',label);
        qc.(label) = struct('file',path,'name',con.name,'weights',c, ...
                            'variance_factor',variance);
    end
    if ~isfield(qc,label)
        qc.skipped.(label) = 'Missing or unexpected PPPI weights; inspect MinEvents and xCon';
    end
end
end
