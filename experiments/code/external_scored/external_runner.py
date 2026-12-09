"""Freeze and execute one external arm against the archived ERA scenario pairs."""
import argparse
from collections import Counter
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
from uuid import uuid4

from protocol import CODE, CORE_ARCHIVE_SHA, CORE_MANIFEST_SHA, canonical, digest, pair, schedule, score, sha
from bridge import Attempt, component, pair_evidence
from runner import directory, publish, read, run_lock
from smoke import _bundle_pins, _child_env, _require_worker_success, _stop_group, harness, stage_sources

HERE = Path(__file__).resolve().parent
SETUP = Path('/root/autodl-tmp/era-setup-5.1')
ARCHIVE_SHA = '92ecdfc4c6155ddf6defa5ef801ef273b800347fa5a24d754167389813641b10'
NAV_ACTOR = '85f9861e2d58813c86fe8f986ad3441fe351e7c36d93ddcdc9562391ad76eb6a'
NAV_CHECKPOINT = '51fa3dbdc6ba89626b5dad3a4638deb53d40aa6f0caa9b289657da4a8e0b60c3'
NAV_SHIELD = 'afd944a3fff90aac6624e3dfee957cb242bdbc4dfde4883e2778cfc5f463490f'
NAV_BUILD = 'e0f965d60528864973ebb2ac985d881de3d4aa8341b8c78c038392c5108c6a9c'


def need(condition, detail):
    if not condition:
        raise ValueError(detail)


def pins(arm):
    files = ['external_scored/'+name for name in ('protocol.py','worker.py','external_runner.py','analyze.py')]
    files += ['scored_eval/'+name for name in ('metrics.py','runner.py','plan.py')]
    if arm == 'nmpc':
        files += ['external_nmpc/'+name for name in ('adapter.py','native.py','matrix.py','DEVELOPMENT_MATRIX.json')]
    else:
        files += ['external_navrl/'+name for name in ('adapter.py','development.py','build_shield.py','shield_cli.cpp',
                                                    'upstream_pins.json','upstream_tree.json','era_bridge_pins.json')]
    return dict(_bundle_pins(), **{name:sha(CODE/name) for name in files})


def controller(args):
    if args.arm == 'nmpc':
        selection = read(args.selection)
        asset = args.asset
        build = read(asset/'build.json')
        pin = sha(asset/'build.json')
        need(selection['receipts'] == 48 and selection['build_manifest_sha256'] == pin and
             selection['build'] == dict(build, manifest_sha256=pin) and
             (selection['horizon'],selection['weight']) == (build['horizon'],build['weight']) and
             sha(asset/build['library']) == build['library_sha256'] and sha(asset/'ocp.json') == build['ocp_sha256'],
             'NMPC selection/build identity mismatch')
        return dict(horizon=build['horizon'],weight=build['weight'],build_sha256=pin,
                    selection_sha256=sha(args.selection), library_sha256=build['library_sha256'],
                    ocp_sha256=build['ocp_sha256'], sensor='shared ERA 3 m detector; observable present state')
    nav = CODE/'external_navrl'
    checkpoint = nav/'upstream/ros1/navigation_runner/scripts/ckpts/navrl_checkpoint.pt'
    build = args.asset.with_name('shield_build.json')
    need(sha(checkpoint) == NAV_CHECKPOINT and sha(args.asset) == NAV_SHIELD and sha(build) == NAV_BUILD,
         'NavRL checkpoint or qualified native shield differs')
    return dict(label='NavRL-3D with repaired native shield', actor_state_sha256=NAV_ACTOR,
                checkpoint_sha256=NAV_CHECKPOINT, shield_sha256=NAV_SHIELD, shield_build_sha256=NAV_BUILD,
                sensor='observable 4 m PhysX rays (36 x 4) and ray-derived tracks; ERA detector for scoring only')


def verify_references(args):
    need(sha(args.references) == 'd82589f055e6f70359844ad7191880001d55c1851c03c5d5e0b6b45d415a9492', 'qualified core references changed')
    references = read(args.references)
    refs = {(c['difficulty'],c['scenario']):c['shared'] for c in references['cases']}
    need(references['core_archive_sha256'] == CORE_ARCHIVE_SHA and references['core_manifest_sha256'] == CORE_MANIFEST_SHA
         and list(refs) == schedule() and len(references['cases']) == 160, 'reference identity or coverage mismatch')
    return refs


def manifest_for(args):
    verify_references(args)
    need(sha(args.archive) == ARCHIVE_SHA, 'pinned ERA sources differ')
    runtime = subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'], text=True).strip()
    need(runtime == 'NVIDIA GeForce RTX 5090 D, 595.71.05', f'unqualified device/driver: {runtime}')
    need(sha(args.isaac) == '0737e3da91c91b866b231002498bf2430e9268011a2110caa10d369270ba3a79', 'qualified Isaac launcher changed')
    return dict(schema='era-external-followup-v1', arm=args.arm, horizon=2000, timeout_seconds=600,
                schedule=[list(row) for row in schedule()], schedule_sha256=digest(schedule()),
                references_sha256=sha(args.references), core_archive_sha256=CORE_ARCHIVE_SHA,
                archive_sha256=ARCHIVE_SHA, code_sha256=pins(args.arm), controller=controller(args),
                runtime=dict(gpu_driver=runtime, isaac='5.1.0', python_sha256=sha(args.isaac)),
                metric='(decisions-warnings-collisions)/max(1,decisions); shared pre-action detector count, goal suppresses terminal incident counters',
                pairing='Exact reset and first-action shared-state and exogenous digests. Exclude arm observation payloads and ERA detector device label.',
                exposure='Follow-up after core outcomes were known. Historical training seed inventory incomplete.',
                failures='Controller failures: hover and retain. Technical failures: stop arm and retain attempts. Resume on identical ID after correcting technical failure.',
                analysis=dict(delta='external minus frozen Episode 100 ERA', unit='paired scenario within difficulty',
                              confidence=.95, replicates=10000, seed=24785, rng='NumPy PCG64', method='linear percentile',
                              shield_intervention='successful shield changes any requested axis by >1e-5 m/s'))


def actuator_error(frame, arm):
    a = frame['actuator']
    if arm == 'nmpc':
        replay = a['replayed']
        fields = ('requested','setter_argument','immediate_readback','post_physics_velocity')
    else:
        replay = a['command']
        fields = ('planned_world','applied_world','immediate_readback_world','post_physics_world')
    need(a['physics_step_after'] == a['physics_step_before']+1, 'physics step delta differs from one')
    error = 0.
    for field in fields:
        value = a[field]
        need(len(value) == len(replay) == 3 and all(map(math.isfinite, (*value,*replay))), 'nonfinite actuator')
        if not field.startswith('post_'):
            error = max(error, *(abs(x-y) for x,y in zip(value,replay)))
    need(error <= 1e-5, 'actuator readback mismatch')
    return error


def validate(attempt, manifest, level, seed, reference):
    need(all(not (attempt.path/name).exists() for name in ('worker_failure.json','failure.json','failed_frame.json')),
         'attempt has a failure record')
    row = read(attempt.path/'episode.json')
    arm = manifest['arm']
    need((row['arm'],row['difficulty'],row['scenario']) == (arm,level,seed), 'episode identity mismatch')
    pre = read(attempt.path/'pre_action.json')
    need((pre['exogenous']['difficulty'],pre['exogenous']['scenario']) == (level,seed) and
         pre['digests'] == pair_evidence(*(pre[name] for name in ('reset','first_action','exogenous'))),
         'pre-action provenance mismatch')
    shared = pair(pre, reference)
    expected_hash = manifest['controller']['library_sha256' if arm=='nmpc' else 'actor_state_sha256']
    need(row['frozen'] == dict(before=expected_hash, after=expected_hash), 'frozen state mismatch')
    trace = attempt.path/'trace.jsonl'
    need(trace.resolve(strict=True) == trace and trace.stat().st_size == row['trace_bytes'] and
         sha(trace) == row['trace_sha256'], 'trace bytes or digest mismatch')
    d = w = c = n = 0
    goal = False
    maximum = 0.
    counts, statuses, branches = Counter(), Counter(), Counter()
    with trace.open('rb') as stream:
        for line in stream:
            import json
            frame = json.loads(line)
            need(not goal and frame['step'] == n and all(draw['key'][0]==n for draw in frame['spawn_draws']),
                 'trace or exogenous step sequence mismatch')
            maximum = max(maximum,actuator_error(frame,arm))
            n += 1
            d += bool(frame['object_ids'])
            out = frame['outcome']
            goal = out['goal_reached']
            need(frame['decision_count'] == d, 'trace decision counter mismatch')
            w += (not goal)*out['warning']
            c += (not goal)*out['collision']
            counts['all_frame_collisions'] += out['collision']
            if arm == 'nmpc':
                solve = frame['trace']
                statuses[str(solve['native_status'])] += 1
                fallback = solve['fallback_reason'] is not None
                counts['fallback_steps'] += fallback
                counts['deadline_misses'] += solve['deadline_missed']
                need(not fallback or frame['actuator']['requested'] == [0,0,0], 'non-hover NMPC fallback')
            else:
                a = frame['actuator']
                status = a['shield_status']
                branches[a['branch']] += 1
                counts['shield_calls'] += status in ('ok','error')
                counts['shield_failures'] += status == 'error'
                counts['shield_interventions'] += status == 'ok' and max(abs(x-y) for x,y in zip(a['raw_world'],a['shielded_world'])) > 1e-5
                need(status != 'error' or a['command'] == [0,0,0], 'non-hover shield failure')
    need((n,d,w,c,score(d,w,c)) == tuple(row[k] for k in ('frames','decisions','warnings','collisions','score')) and
         row['counters'] == counts and row['native_status'] == statuses and row['nav_branch'] == branches,
         'historical counters or diagnostics mismatch')
    need(0 < n <= manifest['horizon'] and (goal or n == manifest['horizon']) and
         row['termination'] == ('goal_reached' if goal else 'horizon'), 'episode termination mismatch')
    return dict(attempt=attempt.path.name, trace_sha256=row['trace_sha256'],
                episode_sha256=sha(attempt.path/'episode.json'), pre_action_sha256=sha(attempt.path/'pre_action.json'),
                paired_digests=shared, max_replay_readback_error=maximum)


def execute(root, manifest, resume, refs, launch, prepare=lambda run: None, fixture=False):
    run = Attempt(root) if resume else Attempt.create(root.parent, root.name)
    identity = dict(manifest_sha256=digest(manifest), arm=manifest['arm'], cases=len(refs), fixture=fixture)
    with run_lock(root/'run.lock') as lock_fd:
        if resume:
            need(read(root/'run.json') == identity, 'resume manifest mismatch')
        else:
            publish(root/'run.json',identity)
        source = prepare(run)
        for i,(level,seed) in enumerate(manifest['schedule'],1):
            case = directory(directory(root/level)/str(seed))
            receipt = case/'complete.json'
            if receipt.exists():
                saved = read(receipt)
                old = Attempt(case/component(saved['attempt']))
                check = validate(old,manifest,level,seed,refs[level,seed])
                need(saved == dict(check, wall_seconds=saved['wall_seconds']), 'completed receipt changed')
                continue
            if not fixture:
                need(shutil.disk_usage(root).free >= 5*1024**3, 'less than 5 GiB free on data disk')
            attempt = Attempt.create(case, 'attempt-'+uuid4().hex)
            start = time.monotonic()
            print(f'START {manifest["arm"]} {i}/{len(refs)} {level}/{seed}',flush=True)
            try:
                launch(attempt,level,seed,refs[level,seed],source,lock_fd)
                elapsed = time.monotonic()-start
                check = validate(attempt,manifest,level,seed,refs[level,seed])
                publish(receipt,dict(check,wall_seconds=elapsed))
            except BaseException as exc:
                attempt.write('failure.json',dict(error=str(exc),type=type(exc).__name__,traceback=traceback.format_exc()))
                raise
            print(f'DONE {manifest["arm"]} {i}/{len(refs)} {level}/{seed} {elapsed:.2f}s',flush=True)
        if not (root/'complete.json').exists():
            publish(root/'complete.json',identity)


def live(args,manifest,refs):
    horizon = args.isaac.resolve(strict=True).parent
    harness.ARCHIVE = args.archive
    def prepare(run):
        staged = run.path/'archived_src'
        if staged.exists():
            source_check = Attempt.create(run.path,'source-check-'+uuid4().hex)
            _,pins = stage_sources(source_check)
            for name, pin in pins.items():
                need(sha(staged/name) == pin,f'staged sources differ: {name}')
        else:
            staged,_ = stage_sources(run)
        return staged

    def launch(attempt,level,seed,reference,source,lock_fd):
        argv = [str(args.isaac),'-B',str(HERE/'worker.py'),'--arm',args.arm,'--difficulty',level,'--scenario',str(seed),
                '--manifest',str(args.manifest),'--pin',sha(args.manifest),'--asset',str(args.asset),
                '--source',str(source),'--reference',canonical(reference).decode('ascii')]
        attempt.write('launch.json',dict(argv=argv))
        env = _child_env(attempt)
        for field in ('PYTHONEXE','PYTHONHOME'):
            env.pop(field,None)
        env['LD_LIBRARY_PATH'] = str(SETUP/'deps/root/usr/lib/x86_64-linux-gnu') + (':'+env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
        env['VK_ICD_FILENAMES'] = env['VK_DRIVER_FILES'] = str(SETUP/'deps/nvidia-egl-icd.json')
        with run_lock(SETUP/'validate.lock') as gpu_fd, attempt.open('console.log') as log:
            with subprocess.Popen(argv,cwd=attempt.path,env=env,stdout=log,stderr=subprocess.STDOUT,
                                  start_new_session=True,pass_fds=(lock_fd,gpu_fd)) as child:
                try:
                    _require_worker_success(attempt,child.wait(timeout=manifest['timeout_seconds']))
                finally:
                    _stop_group(child)

    def stop(signum, frame):
        raise InterruptedError(signal.Signals(signum).name)
    signal.signal(signal.SIGTERM,stop)
    need(args.root.parent.resolve(strict=True).is_relative_to(Path('/root/autodl-tmp')) and
         not args.root.is_relative_to(CODE.parent) and not args.root.is_relative_to(SETUP), 'protected output path')
    execute(args.root,manifest,args.resume,refs,launch,prepare)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('freeze','dry-run','run'))
    parser.add_argument('--arm',choices=('nmpc','navrl'),required=True)
    for name in ('references','isaac','archive','asset','manifest','selection','root'):
        parser.add_argument('--'+name,type=lambda p:Path(p).absolute(),required=name not in ('selection','root'))
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    manifest = manifest_for(args)
    if args.command == 'freeze':
        publish(args.manifest,manifest)
    else:
        need(read(args.manifest) == manifest,'external manifest mismatch')
    print(dict(arm=args.arm,scenarios=Counter(level for level,_ in manifest['schedule']),manifest_sha256=sha(args.manifest)),flush=True)
    if args.command == 'run':
        live(args,manifest,verify_references(args))


if __name__ == '__main__':
    main()
