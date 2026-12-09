"""Development arm: frozen ERA, changing only the membership used for the final average."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'heldout_eval'))
import controllers
import torch

ARM='era_ep100_all_survivors'


def _replace_selection(trace, ref):
    if ref['selection'] != 'cluster':  # Empty, single survivor, or mandatory nearest fallback.
        return ref
    passed=torch.tensor(ref['screen_mask'],dtype=torch.bool,device='cpu')
    rows=trace['ranked_rows'][:controllers.K]  # never the sixth spare
    actions=controllers._cpu([r['action'] for r in rows])[passed]
    w=controllers._cpu(ref['weights'])[passed]
    # Same epsilon, dtype, operation and summation order as archived clustered selection.
    action=((w/(w.sum()+1e-6)).unsqueeze(1)*actions).sum(dim=0)
    diagnostic=dict(ref,selection='all_survivors_average',neighborhoods=[],
                    selected_row_ids=[r['id'] for r,take in zip(rows,ref['screen_mask']) if take])
    diagnostic.pop('selected_neighborhood_center_id',None)
    return controllers._command(controllers._cpu(trace['base_velocity']),action,diagnostic)


@torch.inference_mode()
def replay(trace):
    if trace['arm']=='era_ep100':return controllers.replay(trace)
    if trace['arm']!=ARM:raise ValueError('unsupported clustering follow-up arm')
    base=controllers.replay(dict(trace,arm='era_ep100'))
    return _replace_selection(trace,base)


class AllSurvivors:
    arm=ARM
    def __init__(self,core):
        if core.arm!='era_ep100':raise ValueError('requires the full screened ERA controller')
        self.core=core

    @torch.inference_mode()
    def decide(self,events,ego_pos,goal):
        t=self.core.decide(events,ego_pos,goal)
        out=_replace_selection(t,t)
        return dict(out,arm=self.arm)
