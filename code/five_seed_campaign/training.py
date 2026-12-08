"""Training extensions to the pinned pilot, with named epoch/episode hooks."""
from __future__ import annotations
import ast
from pathlib import Path
import sys

from campaign import need, sha
from checkpoints import Checkpoints, restore_rng, snapshot_rng


def instrument(fn, namespace, path, edits):
    text=path.read_text(encoding='utf-8-sig')
    tree=ast.parse(text)
    funcs=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name==fn]
    need(len(funcs)==1,f'archive training definition missing: {fn}')
    body=ast.get_source_segment(text,funcs[0])
    for marker,replacement in edits:
        need(body.count(marker)==1,f'training hook mismatch in {fn}: {marker}')
        body=body.replace(marker,replacement)
    exec(compile(body,str(path),'exec'),namespace)
    return namespace[fn]


def encoder_hook(src, c, out, device, checkpoints):
    import torch
    path=src/'b_pretrain.py'
    ns=c.pretraining_namespace(path,device)
    agent=ns['EventCentricAgent']()
    initial=c.model_hash(agent.encoder)
    rows=c.dataset(src)
    latest=checkpoints.latest()
    state=torch.load(latest[1],map_location='cpu',weights_only=True) if latest else None
    start=0 if latest is None else latest[0]
    if state:
        need(state['initial']==initial and state['epoch']==start,'encoder checkpoint epoch/initial identity mismatch')
        if any(k.startswith('pretrain_head.') for k in state['model']):
            agent.pretrain_head=torch.nn.Linear(128,3).to(device)
        agent.load_state_dict(state['model'],strict=True)
    else:
        ns['build_memory'](agent,rows)  # same initial build as the pilot
    def begin(optimizer):
        if state:
            optimizer.load_state_dict(state['optimizer'])
            if state['head_grads']:
                for p,g in zip(agent.pretrain_head.parameters(),state['head_grads']):
                    p.grad=g.to(device) if g is not None else None
            restore_rng(state['rng'])
        return start
    def end(epoch,optimizer):
        data=dict(epoch=epoch,initial=initial,model=agent.state_dict(),optimizer=optimizer.state_dict(),
                  rng=snapshot_rng(device),head_grads=[p.grad for p in agent.pretrain_head.parameters()])
        checkpoints.save(epoch,lambda f:torch.save(data,f))
    ns.update(begin_checkpoint=begin,end_checkpoint=end)
    fn=instrument('pretrain_encoder',ns,path,[
        ('    build_memory(agent, dataset)\n\n    loader', '    start = begin_checkpoint(optimizer)\n    if start == 0:\n        build_memory(agent, dataset)\n\n    loader'),
        ('range(epochs)', 'range(start, epochs)'),
        ('        if epoch < epochs - 1:\n            build_memory(agent, dataset)',
         '        if epoch < epochs - 1:\n            build_memory(agent, dataset)\n        end_checkpoint(epoch + 1, optimizer)')])
    fn(agent,rows,c.PROTOCOL['pretrain_batch_size'],c.PROTOCOL['pretrain_epochs'])
    final=c.model_hash(agent.encoder)
    need(initial!=final,'unchanged encoder')
    target=out/'agent_pretrained.pt'
    ns['save_model'](agent,target)
    ns['build_memory'](agent,rows)  # preserve the pilot's terminal rebuild; not an inference artifact
    c.dump(out/'fresh_initialization.json',dict(predecessor_checkpoint=None,training_seed=c.PROTOCOL['training_seed'],encoder_tensor_sha256=initial,runtime=c.profile(device)))
    c.dump(out/'pilot_receipt.json',dict(stage='pretrain',seed=c.PROTOCOL['training_seed'],count=len(rows),epochs=10,
        initial_encoder_sha256=initial,final_encoder_sha256=final,dataset_sha256=c.DEMO_SHA,
        protocol_sha256=c.sha(c.HERE/'protocol.json'),artifacts={target.name:c.sha(target)},runtime=c.profile(device)))


def bc_hook(src,c,out,device,checkpoints):
    import torch
    c.bootstrap(src)
    from bruce_code.methods.bc import core
    from bruce_code.config import TrainConfig
    from bruce_code.schemas import Experience
    approval=c.approval(c.HERE/'bc_approval.json')
    need(approval['bc_contract']=='direct-full-velocity','wrong BC approval')
    rows=[Experience(event_list=e,action=a) for e,a in c.dataset(src)]
    model=core.BehavioralCloningPolicy(device=str(device))
    initial=c.model_hash(model)
    latest=checkpoints.latest()
    state=torch.load(latest[1],map_location='cpu',weights_only=True) if latest else None
    start=0 if not latest else latest[0]
    def begin(optimizer):
        if state:
            need(state['initial']==initial and state['epoch']==start,'BC checkpoint epoch/initial identity mismatch')
            model.load_state_dict(state['model'],strict=True)
            optimizer.load_state_dict(state['optimizer'])
            restore_rng(state['rng'])
        return start
    def end(epoch,optimizer):
        data=dict(epoch=epoch,initial=initial,model=model.state_dict(),optimizer=optimizer.state_dict(),rng=snapshot_rng(device))
        checkpoints.save(epoch,lambda f:torch.save(data,f))
    ns=dict(vars(core),begin_checkpoint=begin,end_checkpoint=end)
    path=src/'methods/bc/core.py'
    fn=instrument('train_behavioral_cloning',ns,path,[
        ('for _ in range(train_config.epochs):','for epoch in range(begin_checkpoint(optimizer), train_config.epochs):'),
        ('            optimizer.step()','            optimizer.step()\n        end_checkpoint(epoch + 1, optimizer)')])
    fn(model,rows,TrainConfig(epochs=10,batch_size=16,lr=0.001,device=str(device)))
    final=c.model_hash(model)
    need(initial!=final,'unchanged BC model')
    target=out/'bc_policy.pt'
    core.save_behavioral_cloning_policy(model,target)
    approval_hash=c.sha(c.HERE/'bc_approval.json')
    c.dump(out/'fresh_initialization.json',dict(predecessor_checkpoint=None,seed=c.PROTOCOL['training_seed'],initial_tensor_sha256=initial,approval_sha256=approval_hash,runtime=c.profile(device)))
    c.dump(out/'pilot_receipt.json',dict(stage='bc',seed=c.PROTOCOL['training_seed'],count=len(rows),epochs=10,
        initial_tensor_sha256=initial,final_tensor_sha256=final,bc_contract=approval['bc_contract'],approval_sha256=approval_hash,
        dataset_sha256=c.DEMO_SHA,protocol_sha256=c.sha(c.HERE/'protocol.json'),artifacts={target.name:c.sha(target)},runtime=c.profile(device)))


def curriculum_hook(train,src,c,out,device,checkpoints,predecessor,publish):
    import torch
    from collections import Counter
    def np_state(rng):
        kind,keys,pos,has,cached=rng.get_state()
        return kind,keys.tolist(),pos,has,cached
    def after(sim,goal_rng,entry):
        intr=sim.intruder_controller
        need(not intr.log_probs and not intr.rewards,'intruder optimizer buffers were not flushed')
        c.sync(device)
        def body(prim):
            pos,quat=prim.get_world_pose()
            return [list(map(float,x)) for x in (pos,quat,prim.get_linear_velocity(),prim.get_angular_velocity())]
        physical=dict(ego=body(sim.ego), step=int(sim.world.current_time_step_index),
            active=[x.name for x in sim.active_scenario_intruders],
            intruders=[dict(name=x.name,body=body(x.prim),step_count=getattr(x,'step_count',None)) for x in sim.intruders])
        data=dict(entry=entry,model=sim.agent.state_dict(), trainer_optimizer=sim.optimizer.state_dict(),physical=physical,
                  bank={k:getattr(sim.agent.memory,k) for k in ('latents','actions','reliability')},
                  adversary_model=intr.policy.state_dict(),adversary_optimizer=intr.optimizer.state_dict(),
                  goal_rng=np_state(goal_rng),scenario_rng=np_state(sim.rng),spawner_rng=np_state(sim.spawner.rng),
                  scheduler=vars(sim.scheduler).copy(),rng=snapshot_rng(device))
        checkpoints.save(entry['completed_episodes'],lambda f:torch.save(data,f))
    # The approved continuation policy starts an interrupted curriculum in a new attempt.
    # Episode snapshots retain Python state. Native Isaac scene/solver parity across processes needs its own test.
    fn=instrument('curriculum',dict(vars(train),after_checkpoint=after,publish_curriculum=publish),Path(train.__file__),[
        ('            print(json.dumps(entry), flush=True)',
         '            print(json.dumps(entry), flush=True)\n            after_checkpoint(sim, goal_rng, entry)'),
        ("c.dump(out/'receipt.json', dict(stage='curriculum'", "c.dump(out/'pilot_receipt.json', dict(stage='curriculum'"),
        ('    finally:\n        app.close()', '        publish_curriculum()\n    finally:\n        app.close()')])
    fn(src,out,predecessor,str(device))
