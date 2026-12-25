function writeCurationWaveforms(waveforms, folder)
%WRITECURATIONWAVEFORMS Export corrected DANT waveforms for DANT_UI.
%   Input is the same units x channels x samples [x templates] array passed
%   to the legacy writeNPY call. Keep all unit rows in their original order.
%   FOLDER is the DANT_Curation path (character vector or string scalar).
%   Requires constructNPYheader from DANT/Functions.
%   This function owns only waveforms_corrected.npy.
%   Use a fresh folder for a rerun. It never replaces an existing file.
%
%   Replace the old waveform write in makeCurationData with this call.
%   The original waveforms and all other DANT exports are unchanged.

filename = fullfile(char(folder), 'waveforms_corrected.npy');
assert(~isfile(filename), 'Waveform file already exists: %s', filename);
nUnits = size(waveforms, 1);
dims = ndims(waveforms);
assert(dims == 3 || (dims == 4 && size(waveforms, 4) == 2), ...
    'Expected units x channels x samples [x 2].');
shape = size(waveforms);
% Specify the unit dimension explicitly, even for a single unit.
header = constructNPYheader('single', [shape(2:end), nUnits]);
temp = [filename, '.part'];
fid = fopen(temp, 'w', 'ieee-le');
assert(fid >= 0, 'Cannot open %s', temp);
cleanup = onCleanup(@() fclose(fid));
fwrite(fid, header, 'uint8');
for first = 1:256:nUnits
    rows = first:min(first + 255, nUnits);
    block = permute(single(waveforms(rows, :, :, :)), [2:dims, 1]);
    count = fwrite(fid, block, 'single');
    assert(count == numel(block), 'Incomplete waveform file: %s', temp);
end
clear cleanup
movefile(temp, filename);
end
