"""Read-only seed 7260100 admission: never launch, resume or overwrite training."""
from pathlib import Path
import argparse, hashlib, json, subprocess, sys, tarfile
R=Path(__file__).resolve().parents[2]; P=R/'issues/training_repeat_pilot'
H=lambda b:hashlib.sha256(b).hexdigest()
def check(ok,msg):
    if not ok: raise ValueError(msg)
def read(p): return json.loads(p.read_bytes())
def digest(p,expected): check(H(p.read_bytes())==expected,f'hash mismatch: {p} (expected {expected})')
def clean(p):
    x=read(p);check(x['exit_code']==0 and x['interrupted'] is False,f'unclean process: {p}')
DATA='03fed5f0c340fefb67d51fc767811d978831da1665a182f4fb579e7ff09c64be'; PROTO='1c87316bdb41007dfb8eda6f6b204c3a3a2140ed91236d8a60241fe0e01fb714'; BC='ce5396eff3ebe67693c891d70ec8064e160b004551375ceafcf844ea40665c7f'; PRE='d674149d73ee138beea8efb3b4d9aa4e7fa158461a765e0aabd47ab69207c96a'; APPROVAL='570371f35d805afb47a1c6477c26e401ed47d7ee35669d56b1cbb9493acb436f'
def local(stage,folder,name,sha):
    r=read(folder/'receipt.json'); f=read(folder/'fresh_initialization.json');clean(folder/'process.json');digest(folder/name,sha)
    for k,v in dict(stage=stage,seed=7260100,epochs=10,count=27075,dataset_sha256=DATA,protocol_sha256=PROTO).items():check(r[k]==v,f'{folder}/receipt.json: wrong {k}')
    check(r['artifacts'][name]==sha and f['predecessor_checkpoint'] is None and r['runtime']['device']=='cpu','wrong lineage or device: '+str(folder)); key='tensor' if stage=='bc' else 'encoder'; check(r[f'initial_{key}_sha256']!=r[f'final_{key}_sha256'],'unchanged fitted state');check(r[f'initial_{key}_sha256']==f[('initial_tensor_sha256' if stage=='bc' else 'encoder_tensor_sha256')],'initial digest mismatch')
    if stage=='bc':check(r['bc_contract']=='direct-full-velocity' and r['approval_sha256']==APPROVAL,'wrong BC command approval')
    print('SKIP',stage,sha,'receipt',H((folder/'receipt.json').read_bytes()))
def main():
    p=argparse.ArgumentParser();p.add_argument('--era-run',type=Path);a=p.parse_args();digest(R/'code/training_repeat_pilot/protocol.json',PROTO);digest(P/'BC_APPROVAL.json',APPROVAL)
    local('bc',P/'seed7260100-local-bc-retry2/bc','bc_policy.pt',BC);local('pretrain',P/'seed7260100-local-pretrain/pretrain','agent_pretrained.pt',PRE)
    tar=P/'seed7260100-bc-practice-01.gdIKqkYo.tar.gz';digest(tar,'4c38d58c35b7193336dad3eb4f0276e30e1bd2d1d31b36eb99dc2078a65a5e8d');prefix='seed7260100-bc-practice-01/validate-bc/'
    with tarfile.open(tar) as t:
        get=lambda n:t.extractfile(prefix+n).read();r=json.loads(get('receipt.json'));proc=json.loads(get('process.json'));u=r['actuator_audit'];check(proc['exit_code']==0 and not proc['interrupted'] and r['artifact_sha256']['bc_il']==BC and r['protocol_sha256']==PROTO and r['frames']==32 and u['nonempty']==4 and u['empty']==28 and u['max_per_axis_readback_error_mps']<=1e-5 and u['physics_step_delta_every_frame']==1 and len(set(r['frozen_state_sha256'].values()))==1,'practice receipt mismatch');
        for n,h in r['artifacts'].items():check(H(get(n))==h,'practice hash mismatch: '+n)
        print('SKIP BC practice; receipt',H(get('receipt.json')))
    if not a.era_run:print('AWAIT downloaded ERA run directory; do not restart curriculum.');return
    c=a.era_run/'curriculum';r=read(c/'receipt.json');clean(c/'process.json');check(r['pretrained_sha256']==PRE and r['seed']==7260100,'wrong ERA seed or predecessor');seq=[json.loads(x) for x in (c/'progress.jsonl').read_text().splitlines()];check([x['episode_seed_argument'] for x in seq]==list(range(7260100,7260200)),'incomplete curriculum: expected ordered seeds 7260100..7260199');
    for n in ['agent_finetuned_99.pt','knowledge_bank_snapshot_99.pt']:digest(c/n,r['artifacts'][n]);print(n,r['artifacts'][n])
    print('PRESERVE curriculum pair. Missing flight evidence is not grounds for retraining.',flush=True)
    for n in ['validate-era/receipt.json','validate-era/process.json','summary.json']:check((a.era_run/n).is_file(),f'missing {a.era_run/n}; recover evidence or validate only')
    subprocess.run([sys.executable,'-B',str(P/'verify_era_evidence.py'),str(a.era_run)],check=True);print('SKIP curriculum and ERA practice')
if __name__=='__main__':main()
