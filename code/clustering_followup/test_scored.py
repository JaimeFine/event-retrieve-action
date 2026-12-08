import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import scored
from bridge import pair_evidence, pair_gate


class TestScored(unittest.TestCase):
    def test_schedule_and_counter_contract(self):
        proposal = scored.read(scored.PROPOSAL)
        schedule = proposal['candidate_evaluation']['schedule']
        self.assertEqual(scored.check_schedule(schedule), {'medium': 80, 'extreme': 80})
        with self.assertRaises(ValueError):
            scored.check_schedule(schedule[:-1] + [schedule[0]])
        self.assertEqual(scored.dense(10, 2, 1), 0.7)
        self.assertEqual(scored.dense(0, 0, 0), 0.)
        self.assertEqual(scored.dense(2, 2, 1), -0.5)

    def test_receipt_atomic_resume_pairing_and_lossless_trace(self):
        for fault in ('mismatch', 'interrupt', 'draw_mismatch'):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as folder:
                root = Path(folder).resolve()
                schedule = [{'difficulty': 'extreme', 'scenario': 9243001, 'arm_order': list(reversed(scored.ARMS))}]
                manifest = {'schedule': schedule, 'steps': 2, 'timeout_seconds': 600,
                            'pins': {'artifacts': {'model': 'pin'}}, 'minimum_free_bytes': 0}
                calls = []
                def launch(attempt, arm, scenario, steps, timeout, reference, source, **kwargs):
                    calls.append(arm)
                    second = arm == scored.ARMS[0]
                    first = {'test': 1 if second and fault == 'mismatch' else 0}
                    digests = pair_evidence({}, first, {})
                    attempt.write('pre_action.json', dict(reset={}, first_action=first, exogenous={}, digests=digests))
                    if reference is not None:
                        pair_gate(reference, digests, lambda: None)
                    if second and fault == 'interrupt':
                        raise KeyboardInterrupt
                    selection = 'cluster' if arm == scored.ARMS[0] else 'all_survivors_average'
                    trace = dict(step=0, spawn_draws=[dict(key=[0, 1], value=int(second and fault == 'draw_mismatch'))],
                                 trace=dict(arm=arm, events=[], selection=selection, command=[0., 0., 0.]),
                                 actuator=dict(immediate_readback=[0., 0., 0.], setter_argument=[0., 0., 0.]),
                                 physics_step_before=4, physics_step_after=5)
                    raw = json.dumps(trace).encode()+b'\n'
                    with attempt.open('trace.jsonl') as out:
                        out.write(raw)
                    attempt.write('episode.json', dict(arm=arm, difficulty='extreme', scenario=scenario,
                        requested_horizon=steps, frames=1, termination='goal_reached', unscored=False,
                        trace_bytes=len(raw), decision_count=0, warning_count=0, collision_count=0,
                        timing={}, artifact_sha256={'model': 'pin'}, score_manifest_sha256='fixture',
                        frozen_state_sha256=dict(before='same', after='same'), saved_trace_verification=dict(
                            frames=1, decisions=0, warnings=0, collisions=0,
                            nonempty_observation_inference_verified=False,
                            trace_sha256=hashlib.sha256(raw).hexdigest())))
                with self.assertRaises((ValueError, KeyboardInterrupt)):
                    scored.execute(root/'run', manifest, 'fixture', False, launch)
                run = root/'run'
                first_receipt, = list(run.glob('*/*/complete.json'))
                original = first_receipt.read_bytes()
                self.assertTrue(list(run.glob('*/*/attempt-*/failure.json')))
                self.assertFalse(list(run.glob('*/pair.json')))
                with self.assertRaises(FileExistsError):
                    scored.execute(run, manifest, 'fixture', False, launch)
                fault_was_draw = fault == 'draw_mismatch'
                fault = None
                scored.execute(run, manifest, 'fixture', True, launch)
                self.assertEqual(first_receipt.read_bytes(), original)
                self.assertEqual(calls, [scored.ARMS[1], scored.ARMS[0], scored.ARMS[0]])
                self.assertEqual(len(list(run.glob('*/*/complete.json'))), 2)
                self.assertEqual(len(list(run.glob('*/pair.json'))), 1)
                self.assertEqual(len(list(run.glob('*/*/attempt-*/trace.jsonl.gz'))), 3 if fault_was_draw else 2)
                report = scored.reconcile(run, manifest, 'fixture')
                self.assertEqual(report['receipts'], 2)
                self.assertEqual(report['by_difficulty']['extreme']['paired_mean_difference'], 0.)
                gz = run/first_receipt.parent.relative_to(run)/scored.read(first_receipt)['attempt']/'trace.jsonl.gz'
                gz.write_bytes(b'invalid')
                with self.assertRaises(ValueError):
                    scored.reconcile(run, manifest, 'fixture')


if __name__ == '__main__':
    unittest.main()
