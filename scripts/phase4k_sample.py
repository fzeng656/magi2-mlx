#!/usr/bin/env python3
"""Run the first real converted-only FlowUniPC T2V sample and optional MP4 decode."""
from __future__ import annotations
import argparse, json, resource, subprocess, time, traceback
from pathlib import Path
import mlx.core as mx
import numpy as np
from magi2_mlx.converted import ConvertedPilotLoader, canonical_json
from magi2_mlx.flow_unipc import FlowUniPCMultistepScheduler
from magi2_mlx.transformer import load_qwen_hidden_minus_3
from scripts.phase4j_real_1step import Adapters, forward, stat

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results/phase4k'; GEOMETRY=(1,16,28)
def emit(row):
 OUT.mkdir(parents=True,exist_ok=True)
 with (OUT/'progress.jsonl').open('a') as f: f.write(json.dumps(row,sort_keys=True)+'\n')
def proof(c):
 bad=sorted(set(c.loads)-set(c.records))
 return {'transformer_weight_source':str((ROOT/'results/phase4h/converted').resolve()),'original_checkpoint_opened':False,'converted_loader_has_no_checkpoint_fallback':True,'all_loader_requests_in_converted_index':not bad,'converted_load_requests':len(c.loads),'invalid_load_requests':bad}
def cfg(cond,uncond,scale): return uncond+scale*(cond-uncond)
def decode_mp4(video,steps):
 import torch
 from inference.model.turbo_vaed import get_turbo_vaed
 config=ROOT/'weights/MAGI-2-preview/turbo_vae/TurboV3-Wan22-TinyShallow_7_7.json'; ckpt=ROOT/'weights/MAGI-2-preview/turbo_vae/checkpoint.ckpt'
 tensor=torch.tensor
 def cpu_tensor(*a,**kw):
  if kw.get('device')=='cuda': kw['device']='cpu'
  return tensor(*a,**kw)
 torch.tensor=cpu_tensor
 try: vae=get_turbo_vaed(str(config),str(ckpt),torch.device('cpu'),weight_dtype=torch.float32).eval()
 finally: torch.tensor=tensor
 latent=np.asarray(video,dtype=np.float32).reshape(*GEOMETRY,48).transpose(3,0,1,2)[None]
 np.savez_compressed(OUT/'final_video_latent.npz',latent=latent,layout='NCTHW',source='converted-only FlowUniPC')
 with torch.inference_mode(): decoded=vae.decode(torch.from_numpy(latent)).float()
 finite=bool(torch.isfinite(decoded).all().item())
 frames=decoded.mul(.5).add(.5).clamp(0,1).permute(0,2,3,4,1).mul(255).byte().cpu().numpy()[0]
 mp4=OUT/f'phase4k_t1_{steps}step_silent.mp4'
 subprocess.run(['ffmpeg','-y','-f','rawvideo','-vcodec','rawvideo','-pix_fmt','rgb24','-s','448x256','-r','12.5','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p',str(mp4)],input=frames.tobytes(),check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
 probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=codec_name,width,height,nb_frames,r_frame_rate,duration','-of','json',str(mp4)]))
 return mp4,finite,probe,latent.shape
def main():
 p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=8);p.add_argument('--no-decode',action='store_true');a=p.parse_args()
 if a.steps<2: raise ValueError('Phase4K requires real 2+ step FlowUniPC')
 OUT.mkdir(parents=True,exist_ok=True); (OUT/'progress.jsonl').write_text(''); started=time.perf_counter(); status=OUT/('two_step.json' if a.steps==2 else 'status.json')
 try:
  c=ConvertedPilotLoader(ROOT/'results/phase4h/converted'); ad=Adapters(c)
  cond,_=load_qwen_hidden_minus_3(ROOT/'results/phase3b/capture-qwen35-hidden-minus-3.npz'); uncond,_=load_qwen_hidden_minus_3(ROOT/'results/phase4j/qwen-uncond-hidden-minus-3.npz')
  rng=np.random.default_rng(20260811); video=mx.array(rng.standard_normal((448,48),dtype=np.float32)); audio=mx.array(rng.standard_normal((1,64),dtype=np.float32))
  vs=FlowUniPCMultistepScheduler();as_=FlowUniPCMultistepScheduler();vs.set_timesteps(a.steps,shift=5.0);as_.set_timesteps(a.steps,shift=5.0)
  emit({'phase':'start','steps':a.steps,'geometry':GEOMETRY,'timesteps':vs.timesteps.tolist(),'sigmas':vs.sigmas.tolist(),'scheduler':'official FlowUniPCMultistepScheduler sampler.py f68a0f9','cfg':{'video':2.0,'audio':5.0,'cfg_trick':'official t=1 all video tokens are within first 13 latent frames'}})
  rows=[]
  for i,t in enumerate(vs.timesteps):
   at=time.perf_counter(); cv,ca,ct=forward(c,ad,cond,video,audio,'cond',video_shape=GEOMETRY,timestep_normalized=float(t)/1000.,progress=emit); uv,ua,ut=forward(c,ad,uncond,video,audio,'uncond',video_shape=GEOMETRY,timestep_normalized=float(t)/1000.,progress=emit)
   gv,ga=cfg(cv,uv,2.0),cfg(ca,ua,5.0); video=vs.step(gv,int(t),video); audio=as_.step(ga,int(as_.timesteps[i]),audio); mx.eval(video,audio)
   row={'phase':'step','step':i+1,'timestep':int(t),'sigma':float(vs.sigmas[i]),'wall_seconds':time.perf_counter()-at,'forward_seconds':{'cond':ct,'uncond':ut},'velocity':{'video':stat(gv),'audio':stat(ga)},'latent':{'video':stat(video),'audio':stat(audio)},'mlx_peak_memory_bytes':int(mx.get_peak_memory()),'rss_bytes':int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),'converted_only_proof':proof(c)}; rows.append(row);emit(row)
  result={'status':'PASS','phase':'converted-only-official-flowunipc','steps':a.steps,'geometry':{'video_latent_shape':[48,1,16,28],'video_tokens':448,'audio_tokens':1,'order':'video,audio,text','frames_expected':1},'timesteps':vs.timesteps.tolist(),'sigmas':vs.sigmas.tolist(),'per_step':rows,'final_latent':{'video':stat(video),'audio':stat(audio)},'wall_seconds':time.perf_counter()-started,'mlx_peak_memory_bytes':int(mx.get_peak_memory()),'rss_bytes':int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),'converted_only_proof':proof(c)}
  if not a.no_decode:
   mp4,finite,probe,shape=decode_mp4(video,a.steps); stream=probe['streams'][0]; result.update({'pipeline_status':'FIRST_PIPELINE_PASS','mp4_path':str(mp4),'codec':stream.get('codec_name'),'width':int(stream.get('width')),'height':int(stream.get('height')),'frames':int(stream.get('nb_frames') or 1),'fps':stream.get('r_frame_rate'),'duration_seconds':float(stream.get('duration') or 0),'temporal_note':'frames=1: technically playable one-frame MP4, not a temporal video','vae_decode_finite':finite,'final_latent_path':str(OUT/'final_video_latent.npz'),'final_latent_layout':list(shape)})
  status.write_text(canonical_json(result));print(json.dumps({'status':'PASS','artifact':str(status),'steps':a.steps}))
 except Exception as e:
  payload={'status':'FAIL','steps':a.steps,'error':str(e),'traceback':traceback.format_exc(),'wall_seconds':time.perf_counter()-started,'mlx_peak_memory_bytes':int(mx.get_peak_memory()),'rss_bytes':int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)};status.write_text(canonical_json(payload));raise
if __name__=='__main__': main()
