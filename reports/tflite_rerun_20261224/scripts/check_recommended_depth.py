"""Full-test spatial PyTorch-versus-TFLite check for the selected B0-lightweight model."""
import json
from pathlib import Path
import numpy as np
import torch
import tensorflow as tf
import export_branch_tflite as ex

HERE=Path(__file__).resolve().parent
LOCAL=HERE.parents[1]
CACHE=LOCAL/'tflite_backfill_20261224'/'test_cache'
BRANCH='2026-12-15-integrated-mobile-comparison-v1'
RUN='integrated_search_depth_mask/runs/gt_raw/cba54ab97556df5a8042'
SEED=44
OUT=HERE.parent/'recommended_spatial_check.json'

class Stats:
    def __init__(self):
        self.count=0;self.total=0.0;self.squared=0.0;self.maximum=0.0
        self.over005=0;self.over010=0;self.over050=0
    def add(self,error):
        e=np.asarray(error,dtype=np.float32).ravel()
        if not len(e):return
        self.count+=len(e);self.total+=float(e.sum(dtype=np.float64))
        self.squared+=float(np.square(e,dtype=np.float64).sum())
        self.maximum=max(self.maximum,float(e.max()))
        self.over005+=int(np.count_nonzero(e>.05))
        self.over010+=int(np.count_nonzero(e>.10))
        self.over050+=int(np.count_nonzero(e>.50))
    def report(self):
        n=self.count
        return {'pixels':n,'mae_m':self.total/n if n else None,
                'rmse_m':(self.squared/n)**.5 if n else None,
                'max_abs_m':self.maximum if n else None,
                'fraction_over_0_05m':self.over005/n if n else None,
                'fraction_over_0_10m':self.over010/n if n else None,
                'fraction_over_0_50m':self.over050/n if n else None}

def main():
    torch.set_num_threads(4)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    output=HERE/'exports'/BRANCH
    samples=ex.sample_paths(LOCAL/'final_baseline_gt_raw_100_fp32'/'final_dataset.csv')
    jobs=ex.collect_jobs([BRANCH],LOCAL,output,list(ex.CONDITIONS.values()),[SEED],None,samples)
    job=next(j for j in jobs if j.run==RUN and j.seed==SEED)
    report=ex.exported_report(job)
    assert report is not None
    model=ex.network_for(job).eval()
    runners={}
    for precision in ex.FORMATS:
        binary=job.output/f'multitask_{precision}.tflite'
        assert ex.digest(binary)==report['formats'][precision]['sha256']
        interpreter=tf.lite.Interpreter(model_path=str(binary),num_threads=4)
        interpreter.allocate_tensors()
        runners[precision]=(interpreter,interpreter.get_signature_runner('serving_default'))
    images=np.load(CACHE/'image.npy',mmap_mode='r')
    sensor=np.load(CACHE/'depth.npy',mmap_mode='r')
    valid=np.load(CACHE/'depth_mask.npy',mmap_mode='r')
    stats={p:{'all':Stats(),'sensor_2_5m':Stats()} for p in ex.FORMATS}
    image_p99={p:[] for p in ex.FORMATS}
    for i in range(len(images)):
        image=np.asarray(images[i],dtype=np.float32)/255.0
        tensor=torch.from_numpy(image.transpose(2,0,1).copy())[None]
        with torch.inference_mode():
            reference=model(tensor,use_geometry=False)['depth'][0,0].numpy()
        truth=sensor[i,0]
        near=(valid[i,0]>0)&np.isfinite(truth)&(truth>=2)&(truth<5)
        for precision,(_,predict) in runners.items():
            actual=predict(image=image[None])['depth'][0,:,:,0]
            if not np.isfinite(actual).all():raise ValueError(f'nonfinite depth: {precision}, image {i}')
            error=np.abs(actual-reference)
            stats[precision]['all'].add(error)
            stats[precision]['sensor_2_5m'].add(error[near])
            image_p99[precision].append(float(np.quantile(error,.99)))
        if (i+1)%100==0:print(f'{i+1}/{len(images)}',flush=True)
    result={'branch':BRANCH,'run':RUN,'seed':SEED,'checkpoint_sha256':job.sha256,
            'final_test_images':len(images),'formats':{p:{'tflite_sha256':report['formats'][p]['sha256'],
                'all_pixels':stats[p]['all'].report(),'sensor_2_5m_pixels':stats[p]['sensor_2_5m'].report(),
                'median_image_p99_abs_m':float(np.median(image_p99[p])),
                'p90_image_p99_abs_m':float(np.quantile(image_p99[p],.9)),
                'max_image_p99_abs_m':max(image_p99[p])} for p in ex.FORMATS}}
    OUT.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
