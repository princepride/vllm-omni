"""Record two actual synthetic requests, server metadata and orderly WebSocket close."""
from pathlib import Path
import json, os, time, runpy
import numpy as np
from openpi_client import websocket_client_policy as client

events=[]
sessions=[]
start=time.monotonic()
def record(kind, **values):
    events.append({"event":kind,"seconds":time.monotonic()-start,**values})

class Recorded(client.WebsocketClientPolicy):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        sessions.append(self)
        record("handshake",metadata=self.get_server_metadata())
    def infer(self,obs):
        record("request",prompt=obs["prompt"],seed=obs["seed"],state=obs["state"].tolist(),images={k:list(v.shape) for k,v in obs["images"].items()})
        actions=super().infer(obs)
        record("response",dtype=str(actions.dtype),shape=list(actions.shape),actions=actions.tolist())
        return actions

client.WebsocketClientPolicy=Recorded
replay=runpy.run_path("tests/e2e/online_serving/test_dm1_flash_openpi.py")["replay"]
replay(os.environ["DM1_ENDPOINT"], Path(os.environ["DM1_CHECKPOINT"])/"examples/piperx",42)
ws=sessions[0]._ws
ws.close(code=1000)
record("close",code=ws.close_code)
assert ws.close_code==1000
with open("/work/openpi.json","w") as f:json.dump(events,f,indent=1,allow_nan=False)
with np.load("/work/native.npz") as native:
    for e in events:
        if e["event"]=="response":
            print("Max TCP difference against offline policy",abs(np.array(e["actions"])-native["optimized_tcp"]).max())
