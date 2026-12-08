"""Fresh initialization and Episode-100 reference curriculum; one seed only."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

import common as c

START = time.perf_counter()


def pretrain(src, out, device):
    c.seed_all(device)
    t = time.perf_counter()
    rows = c.dataset(src)
    loaded = time.perf_counter()
    n = c.pretraining_namespace(src / 'b_pretrain.py', device)
    model = n['EventCentricAgent']()
    initial = c.model_hash(model.encoder)
    assert not hasattr(model, 'pretrain_head')
    c.dump(out / 'fresh_initialization.json', dict(predecessor_checkpoint=None, training_seed=c.PROTOCOL['training_seed'],
            encoder_tensor_sha256=initial, runtime=c.profile(device)))
    target = out / 'agent_pretrained.pt'
    c.checkpoint_absent(target)
    n['build_memory'](model, rows)  # archived main's initial build (also builds inside trainer)
    n['pretrain_encoder'](model, rows, c.PROTOCOL['pretrain_batch_size'], c.PROTOCOL['pretrain_epochs'])
    trained = c.model_hash(model.encoder)
    if initial == trained:
        raise ValueError('ERA encoder unchanged after pretraining')
    n['save_model'](model, target)
    n['build_memory'](model, rows)  # archived terminal build, not serialized or reused
    c.sync(device)
    c.dump(out / 'receipt.json', dict(stage='pretrain', seed=c.PROTOCOL['training_seed'],
            dataset_sha256=c.DEMO_SHA, protocol_sha256=c.sha(c.HERE / 'protocol.json'),
            data_load_seconds=loaded-t, pretraining_seconds=time.perf_counter()-loaded,
            epochs=c.PROTOCOL['pretrain_epochs'], count=len(rows), runtime=c.profile(device),
            initial_encoder_sha256=initial, final_encoder_sha256=trained,
            artifacts={target.name:c.sha(target)}))


def load_curriculum_inputs(src, predecessor, expected_receipt=None):
    import torch
    c.seed_all(torch.device('cpu'))
    if predecessor is None:
        raise ValueError('curriculum requires a completed pretraining stage')
    p = predecessor / 'agent_pretrained.pt'
    receipt = predecessor / 'receipt.json'
    r = c.read(receipt)
    proc = c.read(predecessor / 'process.json')
    init = c.read(predecessor / 'fresh_initialization.json')
    if (expected_receipt and c.sha(receipt) != expected_receipt or
            r['stage'] != 'pretrain' or r['seed'] != c.PROTOCOL['training_seed'] or
            r['dataset_sha256'] != c.DEMO_SHA or r['protocol_sha256'] != c.sha(c.HERE / 'protocol.json') or
            r['epochs'] != c.PROTOCOL['pretrain_epochs'] or r['count'] != 27075 or
            r['artifacts'] != {p.name: c.sha(p)} or
            proc['exit_code'] != 0 or proc['interrupted'] is not False or
            init['predecessor_checkpoint'] is not None or init['training_seed'] != r['seed'] or
            init['encoder_tensor_sha256'] != r['initial_encoder_sha256'] or
            r['initial_encoder_sha256'] == r['final_encoder_sha256']):
        raise ValueError('invalid fresh pretraining stage')
    state = torch.load(p, map_location='cpu', weights_only=True)
    encoder_ns = {'torch': torch, 'nn': torch.nn}
    encoder_path = src / 'era_framework/agents/encoder.py'
    exec(compile(encoder_path.read_bytes(), str(encoder_path), 'exec'), encoder_ns)
    encoder = encoder_ns['EventEncoder']()
    encoder.load_state_dict(state['encoder'], strict=True)
    if (set(state) != {'encoder', 'Psi', 'Gamma'} or c.model_hash(encoder) != r['final_encoder_sha256'] or
            any(t.shape != shape or t.dtype != torch.float32 or not torch.isfinite(t).all()
                for t, shape in ((state['Psi'], (128, 128)), (state['Gamma'], (128, 3))))):
        raise ValueError('invalid pretrained state')
    return p, r, state, c.dataset(src)


def era_progress(completed, launched_at, loop_started_at, now, deadline):
    mean = (now - loop_started_at) / completed
    fields = dict(completed_episodes=completed, elapsed_seconds=now-launched_at,
                  seconds_per_episode=mean)
    if completed == 5 and deadline is not None:
        finish = now + (c.PROTOCOL['curriculum_episodes'] - completed) * mean
        fields.update(estimate_provisional=True, estimated_curriculum_finish_elapsed_seconds=finish-launched_at,
                      fits_cap=finish + 90 <= deadline)
    return fields


def curriculum(src, out, predecessor, requested_device):
    p, r, state, rows = load_curriculum_inputs(src, predecessor, os.getenv('ERA_PRETRAIN_RECEIPT_SHA256'))
    timing = c.read(out/'invocation.json')
    t = time.perf_counter()
    app = c.kit_app(out)
    startup = time.perf_counter() - t
    try:
        import numpy as np
        import omni.kit.app
        import torch
        from collections import Counter
        device = c.torch_device(requested_device)
        c.seed_all(device)
        sys.path.insert(0, str(src / 'era_framework'))
        import macro
        if Path(macro.__file__).resolve() != src / 'era_framework/macro.py' or macro.total_epochs != 100:
            raise RuntimeError('unexpected archived ERA curriculum')
        macro.device = device  # downstream archived modules bind this value during import
        from trainer import Environment
        from trainer.train import Trainer
        if Path(sys.modules[Trainer.__module__].__file__).resolve().parent != src / 'era_framework/trainer':
            raise ValueError('trainer source alias')
        seed = c.PROTOCOL['era_curriculum_first_seed']
        t = time.perf_counter()
        sim = Environment(seed=seed)
        sim.setup_environment()
        # Initialize views once before archived run() performs its per-episode load/reset.
        sim.world.reset()
        setup = time.perf_counter() - t
        t = time.perf_counter()
        sim.agent.encoder.load_state_dict(state['encoder'], strict=True)
        sim.agent.Psi.data.copy_(state['Psi'])
        sim.agent.Gamma.data.copy_(state['Gamma'])
        enc = c.model_hash(sim.agent.encoder)
        if enc != r['final_encoder_sha256']:
            raise ValueError('pretrained encoder hash differs after load')
        with torch.no_grad():
            for event, action in rows:
                sim.agent.memory.add_experiences(sim.agent.encoder(event.to(device)), action.to(device))
        c.sync(device)
        if len(sim.agent.memory.actions) != len(rows):
            raise ValueError('wrong initialized bank size')
        bank_seconds = time.perf_counter()-t
        first_psi = sim.agent.Psi.detach().cpu().clone()
        goal_rng = np.random.RandomState(seed)
        loop = time.monotonic()
        applied = Counter()
        for ep in range(c.PROTOCOL['curriculum_episodes']):
            direction = goal_rng.normal(size=3)
            direction[2] = abs(direction[2])+0.1
            direction /= np.linalg.norm(direction)+1e-8
            sim.ego_goal = sim.ego_start + direction*100.0
            start = time.perf_counter()
            steps_before = applied['physics_steps']
            # Archived run calls world.step once per iteration, after reset; performance telemetry only.
            # The time index at return is read from Isaac, not inferred from the nonempty counter.
            args = dict(steps=c.PROTOCOL['curriculum_max_steps'], episode_seed=seed+ep)
            goal, col, warn, dist, decisions, phys, perf, intr = sim.run(**args)
            index = int(sim.world.current_time_step_index)
            # Archived run resets the world's time index at its start.
            if not 1 <= index <= args['steps'] or not 0 <= decisions <= index:
                raise ValueError(f'unexpected world time index/counter at episode {ep+1}: {index}/{decisions}')
            applied['physics_steps'] = steps_before + index
            c.sync(device)
            entry = dict(episode_index=ep, episode_number=ep+1, episode_seed_argument=seed+ep,
                         goal=bool(goal), collisions=int(col), warnings=int(warn), distance=float(dist),
                         decisions=int(decisions), physics_steps=index, episode_seconds=time.perf_counter()-start,
                         r_phys=float(phys), j_perf=float(perf), intruder_loss=float(intr), bank_rows=len(sim.agent.memory.actions))
            entry.update(era_progress(ep+1, timing['launch_monotonic'], loop, time.monotonic(),
                                      timing.get('era_gate_deadline_monotonic')))
            with (out/'progress.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(entry, allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())
            print(json.dumps(entry), flush=True)
            if entry.get('estimate_provisional'):
                save_curriculum_pair(sim, out, ep, enc, state, 'checkpoint_05.json')
                if not entry['fits_cap']:
                    break
        complete = ep+1 == c.PROTOCOL['curriculum_episodes']
        artifacts = (save_curriculum_pair(sim, out, ep, enc, state) if complete
                     else c.read(out/'checkpoint_05.json')['artifacts'])
        duration = time.monotonic()-loop
        c.dump(out/'receipt.json', dict(stage='curriculum', seed=c.PROTOCOL['training_seed'],
            completed_episodes=ep+1, final_episode_index=ep, simulator_startup_seconds=startup,
            status='COMPLETE' if complete else 'ESTIMATE_OVER_CAP',
            elapsed_seconds=time.monotonic()-timing['launch_monotonic'],
            seconds_per_episode=entry['seconds_per_episode'], initial_bank_rows=len(rows),
            world_setup_seconds=setup, bank_bootstrap_seconds=bank_seconds, curriculum_seconds=duration,
            physics_steps=applied['physics_steps'], physics_steps_per_second=applied['physics_steps']/duration,
            episodes_per_hour=3600*(ep+1)/duration, bank_rows=len(sim.agent.memory.actions),
            dataset_sha256=c.DEMO_SHA, protocol_sha256=c.sha(c.HERE / 'protocol.json'),
            encoder_tensor_sha256=enc, pretrained_sha256=c.sha(p),
            psi_changed=not torch.equal(first_psi, sim.agent.Psi.detach().cpu()),
            artifacts=artifacts, runtime={**c.profile(device),
              'kit_build':getattr(omni.kit.app.get_app(),'get_build_version',lambda:None)()}))
    finally:
        app.close()


def save_curriculum_pair(sim, out, episode_index, encoder_hash, predecessor, receipt_name=None):
    import torch
    if (c.model_hash(sim.agent.encoder) != encoder_hash or
            not torch.equal(sim.agent.Gamma.detach().cpu(), predecessor['Gamma'])):
        raise ValueError('archived refinement modified a frozen encoder/Gamma tensor')
    a = out/f'agent_finetuned_{episode_index}.pt'
    b = out/f'knowledge_bank_snapshot_{episode_index}.pt'
    c.checkpoint_absent(a)
    c.checkpoint_absent(b)
    torch.save(dict(encoder={k:v.cpu() for k,v in sim.agent.encoder.state_dict().items()},
                    Psi=sim.agent.Psi.detach().cpu(), Gamma=sim.agent.Gamma.detach().cpu()), a)
    torch.save({k:getattr(sim.agent.memory,k).cpu() for k in ('latents','actions','reliability')}, b)
    artifacts = {a.name:c.sha(a), b.name:c.sha(b)}
    if receipt_name:
        c.dump(out/receipt_name, dict(completed_episodes=episode_index+1, artifacts=artifacts))
    return artifacts


def bc_train(src, out, device, approval_path):
    a = c.approval(approval_path)  # no model, torch load or training before approval
    c.seed_all(device)
    c.bootstrap(src)
    from bruce_code.methods.bc.core import (BehavioralCloningPolicy, train_behavioral_cloning,
                                           save_behavioral_cloning_policy)
    from bruce_code.config import TrainConfig
    from bruce_code.schemas import Experience
    t = time.perf_counter()
    rows = [Experience(event_list=events, action=action) for events, action in c.dataset(src)]
    loaded = time.perf_counter()
    target = out/'bc_policy.pt'
    c.checkpoint_absent(target)
    model = BehavioralCloningPolicy(device=str(device))  # not build_bc_adapter/load
    initial = c.model_hash(model)
    c.dump(out/'fresh_initialization.json', dict(predecessor_checkpoint=None, seed=c.PROTOCOL['training_seed'],
           initial_tensor_sha256=initial, approval_sha256=c.sha(approval_path), runtime=c.profile(device)))
    model = train_behavioral_cloning(model, rows, TrainConfig(epochs=c.PROTOCOL['bc_epochs'],
                batch_size=c.PROTOCOL['bc_batch_size'], lr=0.001, device=str(device)))
    final = c.model_hash(model)
    if initial == final:
        raise ValueError('BC model unchanged after training')
    save_behavioral_cloning_policy(model, target)
    c.sync(device)
    c.dump(out/'receipt.json', dict(stage='bc', seed=c.PROTOCOL['training_seed'], dataset_sha256=c.DEMO_SHA,
        protocol_sha256=c.sha(c.HERE / 'protocol.json'), approval_sha256=c.sha(approval_path),
        bc_contract=a['bc_contract'], count=len(rows), epochs=c.PROTOCOL['bc_epochs'],
        data_load_seconds=loaded-t, training_seconds=time.perf_counter()-loaded, runtime=c.profile(device),
        initial_tensor_sha256=initial, final_tensor_sha256=final, artifacts={target.name:c.sha(target)}))


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('stage', choices=['pretrain','curriculum','bc'])
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--pins',type=Path,required=True)
    p.add_argument('--device',choices=['cuda','cpu'],required=True)
    p.add_argument('--predecessor',type=Path)
    p.add_argument('--approval',type=Path)
    args=p.parse_args()
    out=Path.cwd()
    if out.name != args.stage or not (out/'invocation.json').is_file():
        p.error('use the supervisor to create an exclusive stage directory')
    c.verify_stage(args.source, c.read(args.pins))
    if args.stage=='pretrain':
        pretrain(args.source,out,c.torch_device(args.device))
    elif args.stage=='curriculum':
        curriculum(args.source,out,args.predecessor,args.device)
    else:
        if not args.approval:
            p.error('BC training requires author approval')
        bc_train(args.source,out,c.torch_device(args.device),args.approval)


if __name__=='__main__':
    main()
