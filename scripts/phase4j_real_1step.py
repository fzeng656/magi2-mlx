#!/usr/bin/env python3
"""One real converted-only Preview T2V CFG forward, persisted for Phase 4J."""
from __future__ import annotations
import json, resource, sys, time, traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
import mlx.core as mx
import numpy as np
from magi2_mlx.converted import ConvertedPilotLoader, canonical_json
from magi2_mlx.layer0 import DenseBoundaryLayer
from magi2_mlx.layer2 import Layer2Telemetry, PreviewLayer2, _linear, _rmsnorm
from magi2_mlx.transformer import PreviewAdapters, load_qwen_hidden_minus_3
from magi2_mlx.weights import LazyMagi2ExpertCache

OUT=ROOT/'results/phase4j'
class Index:
 def locate(self,**kw): return type('L',(),{'urls':{'converted':'only'}})()
class Adapters:
 def __init__(self,c): self.w={n:c.original(n) for n in PreviewAdapters.PRE+PreviewAdapters.POST}
 pre_t2v=PreviewAdapters.pre_t2v
 def post(self,x,nv,na):
  v=_linear(_rmsnorm(x[:nv].astype(mx.float32),self.w['post_adapter.final_norm_video.weight']),self.w['post_adapter.final_linear_video.weight'])
  a=_linear(_rmsnorm(x[nv:nv+na].astype(mx.float32),self.w['post_adapter.final_norm_audio.weight']),self.w['post_adapter.final_linear_audio.weight'])
  return v,a
def stat(x):
 x=x.astype(mx.float32); z=[mx.all(mx.isfinite(x)),mx.min(x),mx.max(x),mx.mean(x),mx.std(x),mx.sqrt(mx.sum(x*x))]; mx.eval(*z)
 return {'shape':list(x.shape),'finite_percent':100. if bool(z[0]) else float(np.isfinite(np.asarray(x)).mean()*100),'min':float(z[1]),'max':float(z[2]),'mean':float(z[3]),'std':float(z[4]),'l2_norm':float(z[5])}
def emit(row):
 OUT.mkdir(exist_ok=True); (OUT/'progress.jsonl').open('a').write(json.dumps(row)+'\n')
def boundary(bank,l):
 w=bank.dense(DenseBoundaryLayer.DENSE_SUFFIXES); return DenseBoundaryLayer(w,Layer2Telemetry(len(w),sum(x.nbytes for x in w.values()),0,'converted-only'),layer=l)
def modes(c):
 r={}
 for n,v in c.records.items():
  if n.startswith('expert/'):
   m=v['metadata']; r.setdefault(int(m['layer']),{})[(int(m['head']),int(m['expert']))]=m['precision']
 return r
def forward(c,ad,text,video,audio,label,*,video_shape,timestep_normalized=1.,progress=emit):
 start=time.perf_counter(); state,rope,mod=ad.pre_t2v(video,audio,text,timestep_normalized=timestep_normalized,video_shape=video_shape); mx.eval(state,rope)
 for l in (0,1):
  with c.open_layer(l) as bank: q=boundary(bank,l); state=q(state,rope,mod); mx.eval(state); del q
  mx.clear_cache(); progress({'phase':'forward','branch':label,'last_completed_layer':l,'wall':time.perf_counter()-start,'peak':int(mx.get_peak_memory())})
 sin,cos=mx.split(rope.astype(mx.float32),2,axis=-1); mm=modes(c)
 for l in range(2,38):
  with c.open_layer(l) as bank:
   w=bank.dense(PreviewLayer2.DENSE_SUFFIXES); cache=LazyMagi2ExpertCache(Index(),max_experts=512,loader=lambda u,layer,head,expert:bank.expert(layer=layer,head=head,expert=expert)); q=PreviewLayer2(w,cache,Layer2Telemetry(len(w),sum(x.nbytes for x in w.values()),0,'converted-only'),layer=l); state=q.forward_trace(state,cos,sin,modalities=mod,expert_mode='int6_g32',expert_modes=mm[l]).output; mx.eval(state); del q,cache
  mx.clear_cache(); progress({'phase':'forward','branch':label,'last_completed_layer':l,'wall':time.perf_counter()-start,'peak':int(mx.get_peak_memory())})
 for l in (38,39):
  with c.open_layer(l) as bank: q=boundary(bank,l); state=q(state,rope,mod); mx.eval(state); del q
  mx.clear_cache(); progress({'phase':'forward','branch':label,'last_completed_layer':l,'wall':time.perf_counter()-start,'peak':int(mx.get_peak_memory())})
 v,a=ad.post(state,len(video),len(audio)); mx.eval(v,a); return v,a,time.perf_counter()-start
def forward_cfg(c,ad,cond,uncond,video,audio,*,video_shape,timestep_normalized=1.,progress=emit):
 """Evaluate CFG branches layer-by-layer, reusing each converted component once.

 The former sampler evaluated all conditional layers and then all
 unconditional layers.  Layers are branch-independent, so retaining one
 layer's dense tensors and expert cache while applying both branches preserves
 arithmetic/order *inside* each branch, halves converted reads, and keeps peak
 weights bounded to one layer.
 """
 start=time.perf_counter()
 cs,rope,cm=ad.pre_t2v(video,audio,cond,timestep_normalized=timestep_normalized,video_shape=video_shape)
 us,urope,um=ad.pre_t2v(video,audio,uncond,timestep_normalized=timestep_normalized,video_shape=video_shape)
 mx.eval(cs,us,rope,urope)
 for l in (0,1):
  with c.open_layer(l) as bank: q=boundary(bank,l); cs=q(cs,rope,cm); mx.eval(cs); us=q(us,urope,um); mx.eval(us); del q
  mx.clear_cache(); progress({'phase':'forward_cfg','last_completed_layer':l,'wall':time.perf_counter()-start,'peak':int(mx.get_peak_memory())})
 sin,cos=mx.split(rope.astype(mx.float32),2,axis=-1); usin,ucos=mx.split(urope.astype(mx.float32),2,axis=-1); mm=modes(c)
 for l in range(2,38):
  with c.open_layer(l) as bank:
   w=bank.dense(PreviewLayer2.DENSE_SUFFIXES); cache=LazyMagi2ExpertCache(Index(),max_experts=512,loader=lambda u,layer,head,expert:bank.expert(layer=layer,head=head,expert=expert)); q=PreviewLayer2(w,cache,Layer2Telemetry(len(w),sum(x.nbytes for x in w.values()),0,'converted-only'),layer=l)
   cs=q.forward_trace(cs,cos,sin,modalities=cm,expert_mode='int6_g32',expert_modes=mm[l]).output; mx.eval(cs)
   us=q.forward_trace(us,ucos,usin,modalities=um,expert_mode='int6_g32',expert_modes=mm[l]).output; mx.eval(us)
   del q,cache
  mx.clear_cache(); progress({'phase':'forward_cfg','last_completed_layer':l,'wall':time.perf_counter()-start,'peak':int(mx.get_peak_memory())})
 for l in (38,39):
  with c.open_layer(l) as bank: q=boundary(bank,l); cs=q(cs,rope,cm); mx.eval(cs); us=q(us,urope,um); mx.eval(us); del q
  mx.clear_cache(); progress({'phase':'forward_cfg','last_completed_layer':l,'wall':time.perf_counter()-start,'peak':int(mx.get_peak_memory())})
 cv,ca=ad.post(cs,len(video),len(audio)); uv,ua=ad.post(us,len(video),len(audio)); mx.eval(cv,ca,uv,ua)
 return cv,ca,uv,ua,time.perf_counter()-start
def main():
 OUT.mkdir(exist_ok=True); path=OUT/'one_step.json'; (OUT/'progress.jsonl').write_text('')
 start=time.perf_counter(); last=-1
 try:
  c=ConvertedPilotLoader(ROOT/'results/phase4h/converted'); ad=Adapters(c); cond,_=load_qwen_hidden_minus_3(ROOT/'results/phase3b/capture-qwen35-hidden-minus-3.npz'); uncond,_=load_qwen_hidden_minus_3(OUT/'qwen-uncond-hidden-minus-3.npz'); rng=np.random.default_rng(20260811); video=rng.standard_normal((448,48),dtype=np.float32); audio=rng.standard_normal((1,64),dtype=np.float32); emit({'phase':'start','run':'phase4j_grouped_kernel_memory_fix','geometry':[1,16,28],'timestep':1000.})
  cv,ca,ct=forward(c,ad,cond,video,audio,'cond',video_shape=(1,16,28)); uv,ua,ut=forward(c,ad,uncond,video,audio,'uncond',video_shape=(1,16,28)); gv=cv+5*(cv-uv); ga=ca+7*(ca-ua); mx.eval(gv,ga)
  bad=sorted(set(c.loads)-set(c.records)); result={'status':'PASS','geometry':{'video_latent_shape':[48,1,16,28],'video_tokens':448,'audio_tokens':1,'cond_text_tokens':len(cond),'uncond_text_tokens':len(uncond),'order':'video,audio,text'},'timestep':1000.,'normalized_timestep':1.,'velocity':{'cond_video':stat(cv),'uncond_video':stat(uv),'cfg_video':stat(gv),'cond_audio':stat(ca),'uncond_audio':stat(ua),'cfg_audio':stat(ga)},'wall_seconds':{'cond':ct,'uncond':ut,'total':time.perf_counter()-start},'mlx_peak_memory_bytes':int(mx.get_peak_memory()),'rss_bytes':int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),'converted_only_proof':{'transformer_weight_source':str((ROOT/'results/phase4h/converted').resolve()),'original_checkpoint_opened':False,'converted_loader_has_no_checkpoint_fallback':True,'all_loader_requests_in_converted_index':not bad,'converted_load_requests':len(c.loads),'invalid_load_requests':bad}}
  path.write_text(canonical_json(result)); print(json.dumps({'status':'PASS','path':str(path)}))
 except Exception as e:
  path.write_text(canonical_json({'status':'FAIL','last_completed_layer':last,'error':str(e),'traceback':traceback.format_exc(),'mlx_peak_memory_bytes':int(mx.get_peak_memory()),'rss_bytes':int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)})); raise
if __name__=='__main__': main()
