import hashlib, gzip, json, os, sys, tarfile
from pathlib import Path
root=Path(sys.argv[1])
def read(desc,verify=True):
    path=root/'blobs'/'sha256'/desc['digest'].split(':')[1]
    assert path.stat().st_size==desc['size'],path.name
    if verify:
        sha=hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(4<<20),b''): sha.update(block)
        assert sha.hexdigest()==path.name,path.name
    return path
assert json.loads((root/'oci-layout').read_bytes())['imageLayoutVersion']=='1.0.0'
entry=json.loads((root/'index.json').read_bytes())['manifests'][0]
man=json.loads(read(entry).read_bytes())
cfg=json.loads(read(man['config']).read_bytes())
assert len(cfg['rootfs']['diff_ids'])==len(man['layers'])==len([h for h in cfg['history'] if not h.get('empty_layer')])
assert cfg['config']['Entrypoint']==["vllm","serve","/models/dm1-flash","--omni","--deploy-config","/opt/dm1-flash/vllm_omni/deploy/dm1_flash.yaml","--host","0.0.0.0","--port","8000"]
assert cfg['architecture']=='amd64' and cfg['os']=='linux'
assert 'PYTHONPATH=/opt/dm1-flash' in cfg['config']['Env']
for desc in man['layers']:
    path=read(desc,'--full' in sys.argv or desc==man['layers'][-1])
assert 'sha256:'+hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest()==cfg['rootfs']['diff_ids'][-1]
with tarfile.open(path) as tf:
    files=[i.name for i in tf if i.isfile()]
    assert all(n.startswith('opt/dm1-flash/vllm_omni/') or n=='opt/dm1-flash/LICENSE' for n in files)
    assert not any(n.endswith(('.bin','.safetensors','.pt','.key','.env','.pyc','.pem','tokenizer.json')) for n in files)
    assert 'opt/dm1-flash/vllm_omni/deploy/dm1_flash.yaml' in files
    assert 'opt/dm1-flash/vllm_omni/diffusion/models/dm1_flash/pipeline_dm1_flash.py' in files
    for n in files:
        if n.endswith('.py') and '/dm1_flash/' in n: compile(tf.extractfile(n).read(),n,'exec')
print(json.dumps({'manifest':entry['digest'],'reference':entry['annotations']['org.opencontainers.image.ref.name'],'layers':len(man['layers']),'source_files':len(files),'full_sha256_recheck':'--full' in sys.argv,'status':'verified'}))
