function test_dat_check_fit
% Synthetic two-session gPPI design. No SPM installation required.
model = tempname;
mkdir(model);
cleaner = onCleanup(@() rmdir(model, 's'));
face = 'HitFace';
object = 'HitObject';
SPM.xX.name = {
    'Sn(1) PPI_HitFace'
    'Sn(1) PPI_HitObject'
    'Sn(1) Y_seedtc'
    'Sn(2) PPI_HitFace'
    'Sn(2) PPI_HitObject'
    'Sn(2) Y_seedtc'
    };
SPM.xX.xKXs.X = [eye(6); eye(6)];
SPM.xX.erdf = 6;
SPM.xX.Bcov = eye(6);
SPM.Sess(1).row = 1:6;
SPM.Sess(2).row = 7:12;
perSession = {{face, object}, {face, object}};
weights = {[1; 0; 0; 1; 0; 0], [0; 1; 0; 0; 1; 0], [1; -1; 0; 1; -1; 0]};
labels = {'face', 'object', 'face-object'};
for i = 1:3
    path = fullfile(model, sprintf('con_%04d.nii', i));
    fid = fopen(path, 'w');
    fwrite(fid, 1, 'uint8');
    fclose(fid);
    SPM.xCon(i).STAT = 'T';
    SPM.xCon(i).c = weights{i};
    SPM.xCon(i).name = labels{i};
    SPM.xCon(i).Vcon.fname = path;
end
qc = dat_check_fit(SPM, perSession, model, face, object);
assert(strcmp(qc.face_condition, face) && strcmp(qc.object_condition, object));
assert(isstruct(qc.face) && isstruct(qc.object) && isstruct(qc.face_object));
assert(exist(qc.face.file, 'file') == 2);
assert(exist(qc.object.file, 'file') == 2);
assert(exist(qc.face_object.file, 'file') == 2);
end
