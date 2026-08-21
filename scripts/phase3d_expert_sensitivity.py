#!/usr/bin/env python3
"""Stream selected MAGI main experts and measure per-expert precision risk."""
from __future__ import annotations

import argparse, gc, json, os, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import mlx.core as mx
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from magi2_mlx.activation_bundle import load_activation_bundle
from magi2_mlx.layer2 import HEAD_DIM, PreviewLayer2
from magi2_mlx.weights import LazyMagi2ExpertCache, LocalMagi2CheckpointIndex, LocalMagi2ExpertLoader, LocalShardReader


def rope(tokens):
    p=mx.arange(tokens,dtype=mx.float32)[:,None]; f=1/(10000.0**(mx.arange(HEAD_DIM//2,dtype=mx.float32)/(HEAD_DIM//2)))
    return mx.cos(p*f), mx.sin(p*f)


def rel(a,b):
    a,b=a.astype(mx.float32),b.astype(mx.float32); d=a-b; mx.eval(a,b,d)
    return float(mx.sqrt(mx.sum(d*d))/mx.maximum(mx.sqrt(mx.sum(b*b)),mx.array(1e-12)))


def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',default=os.environ.get('MAGI2_LOCAL_CHECKPOINT')); p.add_argument('--activation-bundle',required=True); p.add_argument('--output',required=True); args=p.parse_args()
    if not args.checkpoint: p.error('checkpoint required')
    bundle=load_activation_bundle(args.activation_bundle); state=bundle.activation.astype(np.float32); index=LocalMagi2CheckpointIndex.from_path(args.checkpoint); aggregate=defaultdict(lambda: defaultdict(float))
    for layer_no in range(2,38):
        with LocalShardReader(index,max_open_shards=3) as reader:
            cache=LazyMagi2ExpertCache(index,max_experts=2048,loader=LocalMagi2ExpertLoader(reader)); block=PreviewLayer2.from_local(index,reader,cache,layer=layer_no); cos,sin=rope(state.shape[0])
            trace=block.forward_trace(mx.array(state).astype(mx.bfloat16),cos,sin,modality=bundle.modality,expert_mode='bf16'); mx.eval(trace.output,trace.router.indices,trace.router.probs,trace.router.ranked_indices,trace.router.sixth_seventh_margin,trace.router_hidden)
            ids, probs, ranked, margins, hidden=np.asarray(trace.router.indices),np.asarray(trace.router.probs),np.asarray(trace.router.ranked_indices),np.asarray(trace.router.sixth_seventh_margin),np.asarray(trace.router_hidden.astype(mx.float32))
            for h in range(ids.shape[1]):
                for expert in np.unique(ids[:,h,:]):
                    token_slots=np.argwhere(ids[:,h,:]==expert); toks=token_slots[:,0]; slots=token_slots[:,1]; weights=mx.array(probs[toks,h,slots])[:,None]; x=mx.array(hidden[toks,h,:]).astype(mx.bfloat16); loaded=cache.get(layer=layer_no,head=h,expert=int(expert)); bf=loaded.bf16_forward(x); i6=loaded.int4_forward(x,group_size=32,bits=6); i8=loaded.int4_forward(x,group_size=32,bits=8); mx.eval(bf,i6,i8,weights)
                    key=(layer_no,h,int(expert)); a=aggregate[key]; a['usage_count']+=len(toks); a['usage_probability']+=float(np.sum(probs[toks,h,slots])); a['int6_relative_l2_sum']+=rel(i6,bf); a['int8_relative_l2_sum']+=rel(i8,bf); a['int6_weighted_relative_l2_sum']+=rel(i6*weights,bf*weights); a['int8_weighted_relative_l2_sum']+=rel(i8*weights,bf*weights); a['samples']+=1
                for token in range(ids.shape[0]):
                    exposure=1.0/max(float(margins[token,h]),1e-6); aggregate[(layer_no,h,int(ranked[token,h,5]))]['boundary_exposure']+=exposure; aggregate[(layer_no,h,int(ranked[token,h,6]))]['boundary_exposure']+=exposure
            state=np.asarray(trace.output.astype(mx.float32)); del block,cache,trace; gc.collect(); mx.clear_cache(); print(f'phase3d layer={layer_no}',flush=True)
    experts=[]
    for (layer,head,expert),a in sorted(aggregate.items()):
        n=max(a['samples'],1); experts.append({'layer':layer,'head':head,'expert':expert,'usage_count':int(a['usage_count']),'usage_probability':a['usage_probability'],'boundary_exposure':a['boundary_exposure'],'int6_relative_l2':a['int6_relative_l2_sum']/n,'int8_relative_l2':a['int8_relative_l2_sum']/n,'int6_weighted_relative_l2':a['int6_weighted_relative_l2_sum']/n,'int8_weighted_relative_l2':a['int8_weighted_relative_l2_sum']/n})
    Path(args.output).write_text(json.dumps({'activation_bundle':args.activation_bundle,'experts':experts},indent=2,sort_keys=True)+'\n')


if __name__=='__main__': main()
