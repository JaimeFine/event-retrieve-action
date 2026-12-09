"""Load every migrated pair and run four matched unscored flights on the RTX 4090."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from continuation_4090 import FIT_SEEDS, TARGET_GPU, base, check, read, sha
from run_continuation_4090 import ISAAC, LOCK, control_hashes, verified_package

DEV = (('medium',7241000), ('extreme',9241000))


def probe(root):
    import torch
    from worker import c, runtime_profile
    check(torch.cuda.device_count()==1 and torch.cuda.get_device_name()==TARGET_GPU and
          (torch.tensor(2.,device='cuda')*3).item()==6.,'CUDA device or kernel check failed')
    from campaign import put
    out=root/'probe'; out.mkdir()
    app=c.kit_app(out)
    try:
        import omni.kit.app
        model, uuid, driver=[s.strip() for s in subprocess.check_output(['nvidia-smi',
                '--query-gpu=name,uuid,driver_version','--format=csv,noheader,nounits'],text=True).strip().split(',')]
        check(model==TARGET_GPU,'RTX 4090 identity changed')
        version=ISAAC.parent/'VERSION'
        put(root/'runtime.json',dict(gpu_name=model,gpu_uuid=uuid,driver=driver,
              isaac_build=version.read_text().strip(),kit_build=omni.kit.app.get_app().get_build_version(),
              isaac=runtime_profile(),cpu=runtime_profile(),isaac_version_file=str(version),
              isaac_version_file_sha256=sha(version),isaac_python_sha256=sha(ISAAC),cpu_python_sha256=sha(ISAAC),
              isaac_engine_sha256=sha(ISAAC.parent/'kit/python/bin/python3'),curriculum_resume='stage-start-only'))
    finally:
        app.close()


def verify_models(root):
    from campaign import put, sha
    from worker import make_controller
    results = {}
    for seed, fits in read(root/'qualification_inputs.json')['fits'].items():
        results[seed] = {}
        for arm, stage in (('era','curriculum'), ('bc','bc')):
            record = fits[stage]
            paths = {n:Path(record['out'])/n for n in record['model_hashes']}
            check({n:sha(p) for n,p in paths.items()}==record['model_hashes'],'migrated model hash mismatch')
            make_controller(arm,paths,record['model_hashes'],'direct-full-velocity' if arm=='bc' else None)
            results[seed][arm] = record['model_hashes']
    check({int(seed) for seed in results}==FIT_SEEDS,'missing migrated pair')
    put(root/'model_load.json',results)


def flight(root, spec, index):
    from campaign import put, Unit
    from worker import fly
    job=spec['flights'][index]; out=root/f'flight-{index}'
    unit=Unit(**job); ref=None
    if index%2:
        before=root/f'flight-{index-1}'; p=before/'receipt.json'
        ref=dict(out=str(before),files=read(p)['artifacts'],receipt_sha256=sha(p))
    def publish(result):
        f=result['flight']
        check(f['decisions']>0 and f['replay']['nonempty_observation_inference_verified'] and
              f['actuator']['nonempty']==f['decisions'] and f['actuator']['physics_step_delta_every_frame']==1 and
              f['actuator']['max_per_axis_readback_error_mps']<=1e-5,'unscored inference or actuator verification failed')
        for name in result['artifacts']:
            with (out/name).open('rb') as stream:
                os.fsync(stream.fileno())
        put(out/'candidate.json',dict(unscored=True,unit=unit.key,**result))
    os.chdir(out)
    fly(dict(source=spec['source'],train=spec['fits'][str(unit.seed)],reference=ref),
        out,unit,read(root/'runtime.json'),publish)


def supervise(bundle, package, root):
    c,m=base(bundle)
    _,_,memo=verified_package(c,m,bundle,package)
    check(sys.platform=='linux' and root.is_absolute() and root.is_relative_to('/root/autodl-tmp') and
          root.resolve()==root and root.parent.is_dir(),'qualification must use a new persistent disk path')
    for exe in ('screen','timeout','nvidia-smi'):
        check(shutil.which(exe) is not None, f'missing {exe}')
    check(shutil.disk_usage(root.parent).free>=c.DISK,'persistent disk below 24 GiB')
    with c.Lock(LOCK) as fd:
        info=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
        check(not info.strip(),'GPU has a live compute process')
        root.mkdir(mode=0o700)
        input_spec = root/'qualification_inputs.json'
        flights=[]; fits={}
        from dataclasses import asdict
        for i,seed in enumerate(sorted(FIT_SEEDS)):
            difficulty,scenario=DEV[i%2]
            if i < len(DEV):
                for arm in (c.ARMS if i%2==0 else c.ARMS[::-1]):
                    flights.append(asdict(c.Unit(seed,'flight',difficulty,scenario,arm)))
            fits[str(seed)]={stage:memo[f'{seed}-{stage}'] for stage in ('curriculum','bc')}
        c.put(input_spec,dict(source=str(bundle/'source'),fits=fits,flights=flights))
        command=[str(ISAAC),'-B','-u',str(Path(__file__).resolve()),str(bundle),str(package),str(root)]
        def child(args, log, seconds):
            start=time.monotonic()
            with log.open('xb') as f:
                r=subprocess.run(['timeout','--kill-after=8s',str(seconds),*command,*args],
                    stdout=f,stderr=subprocess.STDOUT,pass_fds=(fd,))
            r.check_returncode()
            return time.monotonic()-start
        child(['--probe'],root/'probe.log',120)
        q=read(root/'runtime.json')
        c.gpu_check(q)
        seconds={}
        names=['runtime.json','qualification_inputs.json','model_load.json']
        for i,j in enumerate(flights):
            out=root/f'flight-{i}'; out.mkdir()
            elapsed=child(['--index',str(i)],out/'console.log',240)
            result=read(out/'candidate.json')
            c.verify_files(out,result['artifacts'])
            c.put(out/'receipt.json',dict(**result,wall_seconds=elapsed,exit_code=0))
            if i%2:
                first=out.parent/f'flight-{i-1}'/'receipt.json'
                f=result['flight']
                check(f['pre_action']==read(first)['flight']['pre_action'] and f['reference_receipt']==sha(first) and
                      type(f['shared_draws']) is int and f['shared_draws']>=0,'paired development evidence differs')
            for n in ('receipt.json',*result['artifacts']): names.append(f'flight-{i}/{n}')
            key=f"{j['difficulty']}/{j['arm']}"
            seconds[key]=max(seconds.get(key,0),elapsed)
            print(f"{result['unit']} {elapsed:.3f}s {result['flight']['steps']} steps {result['flight']['termination']}",flush=True)
        c.gpu_check(q)
        c.put(root/'qualification.json',dict(schema=1,**q,carry_sha256=sha(package/'carry_forward.json'),
             qualified_migrated_seeds=sorted(FIT_SEEDS),control_hashes=control_hashes(),worker_seconds=seconds,
             evidence=c.inventory(root,names)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('bundle','package','root'): p.add_argument(n,type=Path)
    p.add_argument('--probe',action='store_true')
    p.add_argument('--index',type=int,choices=range(4))
    a=p.parse_args(); a.bundle=a.bundle.resolve(); a.package=a.package.resolve()
    sys.path.insert(0,str(a.bundle/'code/five_seed_campaign'))
    if a.probe:
        probe(a.root)
        if (a.root/'qualification_inputs.json').is_file(): verify_models(a.root)
    elif a.index is not None: flight(a.root,read(a.root/'qualification_inputs.json'),a.index)
    else: supervise(a.bundle,a.package,a.root)

if __name__=='__main__':
    main()


