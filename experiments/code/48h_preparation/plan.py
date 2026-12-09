"""Generate proposal schedules and exercise paired analysis on labeled synthetic receipts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import random

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'issues/48h_preparation'
SEEDS = [7260100, 7261100, 7262100, 7263100, 7264100]
ARMS = {'training': ['era_episode100', 'bc_direct_epoch10'], 'clustering': ['era_ep100', 'era_ep100_all_survivors']}

def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def integers(obj):
    if type(obj) is int:
        yield obj
    elif isinstance(obj,(list,dict)):
        for item in (obj.values() if isinstance(obj,dict) else obj):
            yield from integers(item)

def proposal(option):
    prev = load(ROOT/'code/scored_eval/manifest.candidate.json')
    prior = set(integers(prev['seed_partitions'])) | set(integers(load(ROOT/'issues/HELD_OUT_RUN_MANIFEST.proposed.json')['candidate_seeds']))
    prior.update(prev['historical_audit']['observed_episode_seeds'])
    prior.update(range(50))  # candidate teacher data collection
    blocks = [set(range(s,s+100)) for s in SEEDS]
    if any(b & prior for b in blocks) or sum(map(len,blocks)) != len(set.union(*blocks)):
        raise ValueError('training seed block collision')
    prior.update(set.union(*blocks))
    offset = 0 if option=='training' else 1000
    ids = {d:list(range(start+offset,start+offset+80)) for d,start in [('medium',7280000),('extreme',9280000)]}
    existing = load(ROOT/'issues/training_repeat_pilot/CLUSTERING_MANIFEST.proposed.json')['candidate_evaluation']['schedule']
    cluster_ids={d:[r['scenario'] for r in existing if r['difficulty']==d] for d in ids}
    if option=='clustering': ids=cluster_ids
    elif set(integers(ids)) & set(integers(cluster_ids)): raise ValueError('training/clustering panel overlap')
    flat = list(integers(ids))
    if len(set(flat))!=160 or prior.intersection(flat):
        raise ValueError('evaluation scenario overlap')
    return dict(status='PROPOSAL FOR AUTHOR APPROVAL', option=option, seeds=SEEDS if option=='training' else ['frozen'],
                scenarios=ids,arms=ARMS[option], horizon=2000, archive_sha256=prev['archive_sha256'],
                frozen_assets=prev['frozen_assets'] if option=='clustering' else {},
                checkpoint_rule='Same final episode-99 ERA model and bank; epoch-10 BC direct' if option=='training' else 'original pinned Episode 100 model and bank in both arms',
                shared_scenarios_across_training_seeds=True, historical_training_inventory_complete=False,
                conditions='Common keyed reset and exogenous inputs; paired initial state; original incident counter order; all episodes including goal and horizon.',
                failure_policy='Keep all attempts. Retry technical errors only with original inputs after diagnosing cause. Preserve first valid receipt. Resolve duplicate valid receipts before analysis.')

def schedule(m):
    for j,seed in enumerate(m['seeds']):
        for d, ids in m['scenarios'].items():
            for i,scenario in enumerate(ids):
                arms=m['arms'] if (i+j)%2==0 else reversed(m['arms'])
                for arm in arms:
                    yield (str(seed),d,scenario,arm)

def analyze(m, rows):
    expected=set(schedule(m)); seen={}
    for row in rows:
        k=(str(row['seed']),row['difficulty'],int(row['scenario']),row['arm'])
        if k not in expected or k in seen: raise ValueError(f'unexpected or duplicate {k}')
        decisions,warnings,collisions=(int(row[n]) for n in ['decisions','warnings','collisions'])
        if min(decisions,warnings,collisions)<0:raise ValueError('negative counter')
        seen[k]=(decisions-warnings-collisions)/max(1,decisions)
    missing=sorted(expected-seen.keys())
    if missing:raise ValueError(f'{len(missing)} missing receipts, first {missing[0]}')
    result={}
    for d,ids in m['scenarios'].items():
        seed_means=[]
        for s in m['seeds']:
            a,b=m['arms']; diffs=[seen[str(s),d,i,a]-seen[str(s),d,i,b] for i in ids];seed_means.append(statistics.mean(diffs))
        row=dict(seed_differences=seed_means,mean_difference=statistics.mean(seed_means))
        if m['option']=='training':
            row['training_seed_SD']=statistics.stdev(seed_means)
            half=2.776445105*row['training_seed_SD']/len(seed_means)**0.5
            row['conditional_t95']=[row['mean_difference']-half,row['mean_difference']+half]
        else:
            rng=random.Random(24785); draws=sorted(statistics.mean(rng.choices(diffs,k=len(ids))) for _ in range(10000)); row['paired_bootstrap95']=statistics.quantiles(draws,n=40,method='inclusive')[::38]
        result[d]=row
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('mode', choices=['generate','dry-run','analyze']);p.add_argument('option',choices=ARMS);p.add_argument('--receipts',type=Path);a=p.parse_args()
    m=proposal(a.option);path=OUT/f'{a.option}.proposal.json'; jobs=list(schedule(m))
    if a.mode=='generate':
        path.write_text(json.dumps(m,indent=2)+'\n');
        with (OUT/f'{a.option}.schedule.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['seed','difficulty','scenario','arm']);w.writerows(jobs)
        return
    if load(path)!=m:raise ValueError('manifest differs from proposed inputs')
    with (OUT/f'{a.option}.schedule.csv').open() as f:
        saved=[(s,d,int(i),arm) for s,d,i,arm in list(csv.reader(f))[1:]]
    if jobs!=saved or len(set(jobs))!=len(jobs):raise ValueError('schedule mismatch')
    if a.mode=='analyze':
        if not a.receipts:p.error('supply normalized verified receipts CSV')
        with a.receipts.open() as f: print(json.dumps(analyze(m,csv.DictReader(f)),indent=2))
        return
    rows=[dict(seed=s,difficulty=d,scenario=i,arm=arm,decisions=10,warnings=int(arm==m['arms'][1]),collisions=0) for s,d,i,arm in jobs]
    result=analyze(m,reversed(rows));assert all(abs(x['mean_difference']-.1)<1e-12 for x in result.values())
    for bad,reason in [(rows[:-1],'missing'),(rows+[rows[0]],'duplicate')]:
        try:analyze(m,bad)
        except ValueError as e:assert reason in str(e)
        else:raise AssertionError(reason)
    print(a.option,len(jobs),'workers;',len(jobs)//2,'pairs; known overlaps=0; shuffled, missing and duplicate receipt fixtures passed. Synthetic scores only.')

if __name__=='__main__':main()

