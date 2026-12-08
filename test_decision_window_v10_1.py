"""Run with python -m unittest test_decision_window_v10_1 (no GUI required)."""
import unittest
from decision_window_v10_1 import DecisionWindow, human_enabled

class DecisionWindowTests(unittest.TestCase):
    def test_short_alert_latched(self):
        w=DecisionWindow(); self.assertTrue(w.observe(True,4.73,{'fault_probability':.6042}))
        w.assign_human(4.73)
        self.assertFalse(w.observe(False,4.76,{'fault_probability':.01}))
        self.assertTrue(w.pending)
        self.assertEqual(w.initial_evidence['fault_probability'],.6042)
        self.assertTrue(w.accepts_human(6.0,4.73,1))
        self.assertFalse(w.human_expired(6.0))
        self.assertTrue(w.human_expired(9.73))
        self.assertFalse(w.accepts_human(9.74,4.73,1))
    def test_ai_wait_then_human_window(self):
        w=DecisionWindow(); w.observe(True,4.73,{})
        w.observe(False,4.76,{})
        self.assertIsNone(w.human_deadline)
        w.assign_human(7.73)
        self.assertTrue(w.accepts_human(12.0,7.73,1))
    def test_no_duplicate_while_pending_or_sustained(self):
        w=DecisionWindow(); w.observe(True,1.,{})
        w.observe(False,1.1,{})
        self.assertFalse(w.observe(True,1.2,{}))
        w.close(); self.assertFalse(w.observe(True,2.,{}))
        w.observe(False,2.1,{})
        self.assertTrue(w.observe(True,2.2,{})); self.assertEqual(w.episode_id,2)
        w.assign_human(2.2); self.assertFalse(w.accepts_human(2.3,2.2,1))
    def test_controls(self):
        self.assertTrue(human_enabled('human-only','MONITORING',False,True))
        self.assertFalse(human_enabled('human-only','MONITORING',False,False))
        for mode in ('static-shared','dynamic-shared','ai-only'):
            self.assertFalse(human_enabled(mode,'AI_PENDING',True,True))
            self.assertFalse(human_enabled(mode,'MONITORING',False,True))
        self.assertTrue(human_enabled('static-shared','HUMAN',True,True))
        self.assertTrue(human_enabled('dynamic-shared','HUMAN',True,True))
        self.assertFalse(human_enabled('dynamic-shared','HUMAN',True,False))

if __name__=='__main__': unittest.main()
