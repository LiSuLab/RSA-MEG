function prov = mv4_prov(script, inputs, t0)
% MV4_PROV  Provenance block: script path + md5, every code file md5, inputs + md5, UTC start/end, host.
P = mv4_paths();
prov.script = script;
prov.script_md5 = mv4_md5(script);
d = dir(fullfile(P.code, '*.m'));
for i = 1:numel(d)
    prov.code_md5.(matlab.lang.makeValidName(d(i).name)) = mv4_md5(fullfile(d(i).folder, d(i).name));
end
prov.inputs = inputs;
prov.inputs_md5 = cellfun(@mv4_md5, inputs, 'UniformOutput', false);
prov.start_utc = t0;
prov.end_utc = char(datetime('now', 'TimeZone', 'UTC', 'Format', 'yyyy-MM-dd''T''HH:mm:ss''Z'''));
[~, host] = system('hostname'); prov.host = strtrim(host);
prov.matlab = version;
prov.fieldtrip = P.ft;
prov.workers = maxNumCompThreads;
end
