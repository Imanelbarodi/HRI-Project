"""V8 transparent authority policy for local simulation only.
Thresholds are pilot settings, not a validated safety controller.
"""
from dataclasses import dataclass, asdict
import math

MODES=('human-only','ai-only','static-shared','dynamic-shared')

@dataclass(frozen=True)
class Policy:
    ai_expected_s: float = 1.5
    human_expected_s: float = 1.0
    ai_deadline_s: float = 3.0
    uncertainty_low: float = .25
    uncertainty_high: float = .85
    review_mm: float = 5.0
    fallback_mm: float = 8.0
    guard_mm: float = 30.0
    hold_s: float = .5
    def __post_init__(self):
        if not all(math.isfinite(v) and v>0 for v in asdict(self).values()): raise ValueError('Invalid policy settings')
        if not 0<self.uncertainty_low<self.uncertainty_high<1: raise ValueError('Invalid uncertainty bounds')
        if not self.review_mm<=self.fallback_mm<self.guard_mm: raise ValueError('Invalid deviation thresholds')
    def evidence(self,p_fault,error_mm,growth_mm_s):
        if not all(math.isfinite(x) for x in (p_fault,error_mm,growth_mm_s)) or not 0<=p_fault<=1 or error_mm<0: raise ValueError('Invalid evidence')
        speed=max(0.,growth_mm_s)
        return {'fault_probability':p_fault,'error_mm':error_mm,'growth_mm_s':growth_mm_s,
                'risk_ai_mm':p_fault*(error_mm+self.ai_expected_s*speed),
                'risk_human_mm':p_fault*(error_mm+self.human_expected_s*speed),
                'projected_ai_mm':error_mm+self.ai_expected_s*speed,
                'projected_human_mm':error_mm+self.human_expected_s*speed}
    def allocate(self,mode,e):
        if mode=='human-only': return 'HUMAN','fixed human authority'
        if mode in ('ai-only','static-shared'): return 'AI_PENDING','fixed AI request'
        if mode!='dynamic-shared': raise ValueError('Unknown condition')
        p=e['fault_probability']
        if self.uncertainty_low<=p<=self.uncertainty_high and max(e['risk_ai_mm'],e['risk_human_mm'])>=self.review_mm:
            return 'HUMAN','ambiguous fault evidence and material projected deviation'
        if e['projected_ai_mm']>=self.guard_mm and e['projected_human_mm']<self.guard_mm:
            return 'HUMAN','human expected to respond before projected deviation guard'
        return 'AI_PENDING','AI first: no initial human escalation criterion'
    def fallback(self,e):
        return 'PAUSE' if e['error_mm']>=self.fallback_mm or e['risk_ai_mm']>=self.fallback_mm else 'CONTINUE'
    def response_owner(self,mode,answer):
        return 'HUMAN' if mode=='static-shared' or (mode=='dynamic-shared' and answer['request_human_input']) else 'AI'
