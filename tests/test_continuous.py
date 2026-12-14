"""Exercise two cycle handoffs, including cancellation and a missing return confirmation (no SDK)."""
import unittest
from threading import Event
from types import SimpleNamespace as S
from unittest.mock import Mock
from yidong_grasping.cell.two_second.cycle_loop import run_pick_cycles


class ContinuousTest(unittest.TestCase):
    def simulate(self, returned=True):
        t=Event();v=Mock();device=Mock();look=Mock();base_planner=object();next_planner=object()
        def target(i):
            return S(identity=(0,-1,i),capture_s=2.,received_s=2.,device_s=1.,sequence=i,speed_report={},grasps=[1])
        first,second=target(1),target(2);v.poll.return_value=first
        look.poll_ready.return_value=S(target=second,planner=next_planner)
        planners=[];targets=[];states=[];r={'completed_feedback_cycles':0}
        def factory(cfg,planner,*args,**kw):
            planners.append(planner)
            def run(target):
                targets.append(target.identity)
                if target is second:t.set()
                return dict(status='cycle_completed_from_feedback',returned_to_wait=returned)
            return S(run=run)
        run_pick_cycles(S(raw={'maximum_observation_age_s':1}),base_planner,device,v,cancelled=t,result=r,
                        reports=[],executors=[],set_phase=lambda stage,**kw:states.append(stage),journal=Mock(),
                        executor_factory=factory,offer_target=Mock(),finish_attempt=Mock(),lookahead=look,clock=lambda:2.1)
        self.assertEqual(planners,[base_planner,next_planner]);self.assertEqual(targets,[first.identity,second.identity]);self.assertEqual(r['completed_feedback_cycles'],2);self.assertEqual(r['status'],'cancelled');self.assertEqual(look.confirm_return.call_count,2);look.claim.assert_called_once_with(look.poll_ready.return_value,base_planner)

    def test_prefetched_second(self):self.simulate()

    def test_no_next_cycle_without_confirmed_return(self):
        with self.assertRaisesRegex(RuntimeError,'回到等待位'):self.simulate(False)

if __name__=='__main__':unittest.main()
