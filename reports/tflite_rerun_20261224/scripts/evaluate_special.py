import csv,json,sys,math,hashlib
from pathlib import Path
from statistics import mean
from export_branch_tflite import digest,read_json,FORMATS
import os
HERE=Path(__file__).parent
LOCAL=HERE.parent.parent
ROOT=LOCAL.parent
DATA=ROOT.parent/"SparseCompletion_data"
branch,run,seed,precision=sys.argv[1:]
seed=int(seed)
folder=LOCAL/run/"gt_raw"
protocol=read_json(folder/"protocol.json")
source=HERE.parent/"followup"/"source"/branch
sys.path.insert(0,str(source))
import numpy as np
import torch
import tensorflow as tf
from torch.utils.data import DataLoader
from dataset import CrossingDataset
from final_baseline import final_inputs
from evaluate_v3 import evaluate_model
torch.set_num_threads(1)
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
rows,coco,identity=final_inputs(DATA)
assert identity==protocol["dataset"]
manifest=folder/"final_dataset.csv"
assert digest(manifest)==protocol["effective_csv_sha256"]
hsv=branch=="2026-12-17-input-color-space-hsv-v1"
scalar=branch=="2026-12-16-depth-entrance-distance-regression-v1"
if hsv:
    from color_space import input_transform
    transform=input_transform("hsv")
else: transform=None
ds=CrossingDataset(manifest,"test",coco,use_teacher=False,max_objects=4,kpt_order="raw",transform=transform)
assert len(ds)==1074
modeldir=HERE/"exports"/branch/branch/run/"gt_raw"/f"seed_{seed}"
binary=modeldir/f"multitask_{precision}.tflite"
report=read_json(modeldir/"tflite_report.json")
assert digest(binary)==report["formats"][precision]["sha256"]
assert report["input"]["color"]==("HSV" if hsv else "RGB")
class Adapter:
    def __init__(self):
        self.interpreter=tf.lite.Interpreter(model_path=str(binary),num_threads=1)
        self.interpreter.allocate_tensors()
        self.predict=self.interpreter.get_signature_runner("serving_default")
        self.entrance_regression="entrance_distance" in report["outputs"]
        if "angle_vector" in report["outputs"]:self.angle_head=True
        if "midpoints" in report["outputs"]:self.midpoint_head=True
    def eval(self): return self
    def __call__(self,x):
        results={}
        for a in x.permute(0,2,3,1).contiguous().numpy():
            for k,v in self.predict(image=a[None]).items():
                assert np.isfinite(v).all(), k
                if k=="depth" and v.shape[-1]==1:v=v.transpose(0,3,1,2)
                key={"keypoints":"keypoints_reg","midpoints":"midpoints_reg"}.get(k,k)
                results.setdefault(key,[]).append(torch.from_numpy(v.copy()))
        return {k:torch.cat(v) for k,v in results.items()}
    def forward_light(self,x):return self(x)["light"]
adapter=Adapter()
opts=dict(final_breakdown=True)
if hsv:opts["entrance_breakdown"]=True
elif scalar:opts["include_entrance"]=True
else:opts.update(common_entrance=True,named_angle=True,angle_length_breakdown=True)
with torch.inference_mode():
    metrics=evaluate_model(adapter,ds,"cpu",batch_size=8,num_workers=0,**opts)
    metrics["n_samples"]=len(ds)
    if not (hsv or scalar):
        from signal_imvisible import external_inputs,evaluate_signal
        _,test,extid=external_inputs(DATA,rows)
        assert len(test)==1044
        metrics.update({"external_"+k:v for k,v in evaluate_signal(adapter,DataLoader(test,batch_size=8,num_workers=0),"cpu").items()})
        metrics["external_n_samples"]=len(test)
    else: extid=None
with (folder/"test_results.csv").open(encoding="utf-8-sig",newline="") as f:
    baseline=next(x for x in csv.DictReader(f) if int(x["seed"])==seed)
keys=["light_macro_f1","point_angle_mae_deg","entrance_2-5m_MAE_m" if not hsv else "2-5m_RMSE"]
if not (hsv or scalar):keys+=["direct_angle_mae_deg","external_light_macro_f1"]
for k in keys:assert math.isfinite(metrics[k]),k
for k in ["entrance_all_count","entrance_2-5m_count","point_angle_count","n_samples"]:
    if k in metrics and k in baseline:assert int(metrics[k])==int(baseline[k]),(k,metrics[k],baseline[k])
mismatches={}
for name,expected in protocol["source_sha256"].items():
    file=source/name
    if not file.is_file():mismatches[name]="not staged";continue
    data=file.read_bytes()
    if expected not in [hashlib.sha256(data).hexdigest(),hashlib.sha256(data.replace(b"\n",b"\r\n")).hexdigest()]:
        mismatches[name]=digest(file)
out=HERE/"evaluation"/branch/run/"gt_raw"/f"seed_{seed}"/f"{precision}_test.json"
out.parent.mkdir(parents=True,exist_ok=True)
output={"branch":branch,"run":run,"seed":seed,"precision":precision,"tflite_sha256":digest(binary),"checkpoint_sha256":report["checkpoint_sha256"],"dataset":identity,"external_dataset":extid,"source_hash_mismatches":mismatches,"metrics":metrics,"pytorch_saved_metrics":{k:float(baseline[k]) for k in keys},"delta_vs_saved":{k:float(metrics[k])-float(baseline[k]) for k in keys}}
tmp=out.with_suffix(".tmp");tmp.write_text(json.dumps(output,indent=2,allow_nan=False,default=lambda x:x.item() if hasattr(x,"item") else x.tolist()),encoding="utf-8");tmp.replace(out)
print(branch,seed,precision,output["delta_vs_saved"],flush=True)