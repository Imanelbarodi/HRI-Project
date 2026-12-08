"""Advisory-only Gemini client for a local simulated robot. No robot control API.
Uses the standard library; API key is read from the environment, never logged.
"""
import json
import os
import queue
import re
import ssl
import threading
import time
import urllib.request
import urllib.error

DEFAULT_MODEL = 'gemini-3.1-flash-lite'
PROMPT_VERSION = 'v8-shared-1'
PROMPT = '''You are a decision-support advisor for a simulated rotary delta robot performing pick-and-place. An external experimental policy assigns final authority to AI or human. Your recommendation may be executed in simulation or reviewed by an operator. Recommend PAUSE or CONTINUE based ONLY on the supplied observable telemetry. Detector probabilities are estimates, not proof of an attack. Active anomaly and unresolved fault are distinct. Nominal tracking error is usually around 3 mm and benign disturbances can cause larger errors. Balance task accuracy against interruption cost; persistent substantial deviations warrant caution. There are no validated collision or damage estimates. Do not suggest changing actuator mappings or bypassing protections. Explain your recommendation briefly using the supplied evidence. Flag uncertainty when human judgment would be useful. Return only the requested JSON.''' 
SCHEMA = {'type':'object','properties':{'action':{'type':'string','enum':['PAUSE','CONTINUE']},'explanation':{'type':'string'},'request_human_input':{'type':'boolean'}},'required':['action','explanation','request_human_input']}


def validate(value):
    if not isinstance(value,dict) or set(value)!=set(SCHEMA['required']):
        raise ValueError('Unexpected response fields')
    if value['action'] not in ('PAUSE','CONTINUE') or type(value['request_human_input']) is not bool:
        raise ValueError('Invalid response values')
    if not isinstance(value['explanation'],str) or not value['explanation'].strip() or len(value['explanation'])>1000:
        raise ValueError('Invalid explanation')
    return value


def call_gemini(snapshot, model, timeout):
    key=os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY')
    if not key: raise RuntimeError('Missing API key')
    if not re.fullmatch(r'[A-Za-z0-9._-]+',model): raise ValueError('Invalid model name')
    body={'systemInstruction':{'parts':[{'text':PROMPT}]},'contents':[{'role':'user','parts':[{'text':json.dumps(snapshot,allow_nan=False)}]}],
          'generationConfig':{'temperature':0.0,'maxOutputTokens':1024,'responseMimeType':'application/json','responseJsonSchema':SCHEMA}}
    req=urllib.request.Request('https://generativelanguage.googleapis.com/v1beta/models/'+model+':generateContent',data=json.dumps(body).encode(),headers={'Content-Type':'application/json','x-goog-api-key':key},method='POST')
    try:
        import certifi
        context=ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context=ssl.create_default_context()
    with urllib.request.urlopen(req,timeout=timeout,context=context) as response:
        result=json.load(response)
    candidate=result['candidates'][0]
    if candidate.get('finishReason')!='STOP': raise ValueError('Incomplete Gemini response')
    raw=''.join(part.get('text','') for part in candidate['content']['parts'] if not part.get('thought',False))
    return validate(json.loads(raw)),result.get('modelVersion',model),result.get('usageMetadata',{})


def mock_response(snapshot,delay):
    time.sleep(delay)
    pause=snapshot['fault_probability']>=.68 and snapshot['tracking_error_mm']>=4
    return {'action':'PAUSE' if pause else 'CONTINUE','explanation':'MOCK (not Gemini): '+('Persistent fault evidence and elevated error.' if pause else 'Evidence at the request time does not meet the mock pause rule.'),'request_human_input':.25<=snapshot['fault_probability']<=.85},'mock',{}


class Advisor:
    """Single outstanding request. Worker never mutates simulation or UI state."""
    def __init__(self,backend,model=DEFAULT_MODEL,timeout=8.,mock_delay=.5):
        self.backend=backend; self.model=model; self.timeout=timeout; self.mock_delay=mock_delay
        self.results=queue.SimpleQueue(); self.pending=None; self.sequence=0

    def submit(self,snapshot,episode,sim):
        if self.pending is not None: return None
        self.sequence+=1
        request={'request_id':self.sequence,'episode_id':episode,'requested_sim_s':sim,'snapshot':snapshot,'submitted_monotonic':time.perf_counter()}
        self.pending=request
        def worker():
            start=time.perf_counter()
            try:
                answer,version,usage=(mock_response(snapshot,self.mock_delay) if self.backend=='mock' else call_gemini(snapshot,self.model,self.timeout))
                result={'status':'ok','answer':validate(answer),'model_version':version,'usage':usage}
            except urllib.error.HTTPError as exc:
                result={'status':'error','error':f'HTTP {exc.code} (check model, key, quota or service status)'}
            except Exception as exc:
                # Do not persist raw exception messages, headers, URLs, or secrets.
                result={'status':'error','error':type(exc).__name__}
            result.update(request_id=request['request_id'],api_latency_ms=(time.perf_counter()-start)*1000,finished_monotonic=time.perf_counter())
            self.results.put(result)
        threading.Thread(target=worker,name='advisory-api',daemon=True).start()
        return request

    def poll(self):
        try: result=self.results.get_nowait()
        except queue.Empty: return None
        request=self.pending; self.pending=None
        return request,result
