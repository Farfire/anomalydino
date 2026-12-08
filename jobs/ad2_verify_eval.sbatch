#!/bin/bash
#SBATCH --job-name=ad2v
#SBATCH -p prod10
#SBATCH --gres=gpu:nvidia_a100_1g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
source ~/anomalydino/venv/bin/activate; cd ~/anomalydino/AnomalyDINO
python - <<'PY'
import numpy as np, sys, os
sys.path.insert(0, os.path.expanduser("~/anomalydino/jobs"))
from src.post_eval import compute_pro, trapezoid
import ad2_eval_stream as E
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score
rng=np.random.default_rng(0); A=[];G=[]
for i in range(12):
    g=np.zeros((200,300),np.uint8)
    if i%2: g[50+i:80+i,100:140+3*i]=255; g[150:160,20:30]=255
    a=gaussian_filter(rng.random((200,300)),3).astype(np.float32)+0.3*(g>0)
    A.append(a);G.append(g)
f,p=compute_pro(A,G)
ref={l:trapezoid(f,p,x_max=l)/l for l in (0.05,0.3)}
ref_px=roc_auc_score((np.array(G)>0).ravel(),np.array(A).ravel())
E.maps=lambda gf,pf,dr,o: ((a,g>0) for a,g in zip(A,G))
fpr,tpr,pros,tp,fpc,npos=E.curves(None,None,None,None)
x=np.concatenate(([0.],fpr,[1.])); y=np.concatenate(([0.],pros,[1.]))
new={l:trapezoid(x,y,x_max=l)/l for l in (0.05,0.3)}
px=np.trapezoid(np.concatenate(([0.],tpr,[1.])),x)
print("SYNTH ref",ref,ref_px,"new",new,px)
PY
R=~/anomalydino/results/ad2-lshots-13285/results_MVTecAD2/dinov2_vits14_448/4-shot_preprocess=agnostic_lshots_s4
D=~/scratch/anomalydino/data/ad2_layout/lighting
for o in vial__regular can__regular fabric__shift_3; do
  /usr/bin/time -v python ~/anomalydino/jobs/ad2_eval_stream.py $D "$R/anomaly_maps/seed=0" $o /tmp/ad2v_$o.json 2>&1 | grep -E "^$o|Maximum resident|Elapsed"
  python -c "import json;m=json.load(open('$R/metrics_seed=0.json'))['$o'];print('OLD $o',m['seg_AUPRO'],m['seg_AUROC'],m['seg_F1'])"
done
