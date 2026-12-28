#!/usr/bin/env bash
set -euo pipefail
cd /opt/dm1-flash
export HOME=/work/home HF_HOME=/work/hf-cache HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 VLLM_HOST_IP=127.0.0.1 CUDA_VISIBLE_DEVICES=0
export DM1_CHECKPOINT=/models/dm1-flash
mkdir -p "$HOME" "$HF_HOME"
python3 -u - <<'PY'
import vllm,torch,vllm_omni,sys
print(sys.version,vllm.__version__,torch.__version__,torch.cuda.get_device_name(0),vllm_omni.__file__)
assert vllm.__version__=='0.36.0' and vllm_omni.__file__.startswith('/opt/dm1-flash/')
import vllm.renderers.types
from vllm_omni.diffusion.data import resolve_model_class_name
print(resolve_model_class_name('/models/dm1-flash'))
assert resolve_model_class_name('/models/dm1-flash')=='DM1FlashPipeline'
PY
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
testargs=(--noconftest -o addopts= -p no:cacheprovider -q --disable-warnings --tb=short -rs)
if [[ "${1:-}" != "serve" ]]; then
python3 -m pytest "${testargs[@]}" -m 'core_model and cuda and H200 and cards_1' tests/diffusion/models/dm1_flash > /work/gpu36.log 2>&1 || { tail -25 /work/gpu36.log; exit 1; }
tail -5 /work/gpu36.log
for opt in native cot; do
    args=()
    if [[ "$opt" = cot ]];then args+=(--cot);fi
    python3 -u benchmarks/dm1_flash/benchmark.py --model "$DM1_CHECKPOINT" --warmup 3 --repeats 20 --seed 42 --report "/work/$opt.json" --outputs "/work/$opt.npz" "${args[@]}" >"/work/$opt.log" 2>&1 || { tail -20 "/work/$opt.log";exit 2; }
    grep -E 'median_ms|p95_ms|normalized_max_abs|passed|dexinf_checked' "/work/$opt.log"
done
fi
python3 -u - <<'PY'
import json,os,subprocess,time,signal,socket,sys
from urllib.request import urlopen
cfg=json.load(open('/work/image.json'))['config']
cmd=cfg['Entrypoint']
if not os.getenv('ISOLATED'):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    cmd[cmd.index('--host')+1]='127.0.0.1'
    cmd[cmd.index('--port')+1]=str(port)
else:port=8000
print('Starting',cmd,flush=True)
with open('/work/service36.log','w') as log:
    p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        for _ in range(180):
            if p.poll() is not None:raise RuntimeError('vllm serve exited '+str(p.returncode))
            try:
                if urlopen('http://127.0.0.1:%d/health'%port,timeout=3).status==200:break
            except OSError:pass
            time.sleep(2)
        else:raise TimeoutError('service did not become healthy')
        print('Health 200',flush=True)
        env=dict(os.environ,DM1_ENDPOINT='ws://127.0.0.1:%d/v1/realtime/robot/openpi'%port,PYTHONPATH='/work:/opt/dm1-flash')
        subprocess.run([sys.executable,'-m','pytest','--noconftest','-o','addopts=','-q','-s','--disable-warnings','--tb=short','-p','no:cacheprovider','tests/e2e/online_serving/test_dm1_flash_openpi.py'],env=env,check=True,timeout=100)
        subprocess.run([sys.executable,'/work/trace_openpi.py'],env=env,check=True,timeout=100)
    finally:
        if p.poll() is None:
            os.killpg(p.pid,signal.SIGTERM)
            try:p.wait(timeout=25)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL)
PY
