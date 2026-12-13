import json,sys,torch,os
from pathlib import Path
cwd=Path(__file__).resolve().parents[3]
os.chdir(cwd)
sys.path.insert(0,str(cwd))
sys.path.insert(0,str(cwd/"training"))
sys.path.insert(0,str(cwd/"tests"/"generation"))
device=torch.device("cuda")
chk=Path("training/checkpoints/equinoxai_k3_chat_a_best.pt")
state=torch.load(chk,map_location="cpu",weights_only=False)
from model.model import EquinoxAI
m=EquinoxAI(); m.load_state_dict(state["model"],strict=True)
m.to(device)
m.eval()
from test_conversation_benchmark import run_with_model
from in_memory_benchmark import benchmark_args
args=benchmark_args(tokens=96,temperature=0.7,top_k=40)
r=run_with_model(m,"calib-96",device,args,step=200)
print(json.dumps({"passed":r["passed"],"total":r["total"],"meaningful":r["meaningful"],"eos_hits":r["eos_hits"],"avg_tokens":round(r["avg_tokens"],3),"avg_repeat":round(r["avg_repeat"],4)},ensure_ascii=False,indent=2))
