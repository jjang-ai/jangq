"""Numerical sanity of the actual quantizer + packing on correlated held-out activations."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'tooling'))
import mlx.core as mx
import numpy as np
from jang_tools.kolibri1.convert import affine_gptq,pack_self_test
from jang_tools.jangh_gptq_chunked import gptq_encode,hweighted,_hinv_upper
from jangtq2.format import h32,h32_both,pack_bitstream,unpack_bitstream
from jangtq2.encode import dequant
mx.random.seed(20261125);pack_self_test()
W=mx.random.normal((2,64,128));x=mx.random.normal((2048,128));x=x+mx.mean(x,axis=1,keepdims=True)*.4;H=(x.T@x)/2048
pk,s,b=affine_gptq(W,H[None],4,64);D=mx.dequantize(pk,s,b,group_size=64,bits=4).astype(mx.float32);e4=float(mx.sum(hweighted(D-W,H[None]))/mx.sum(hweighted(W,H[None])))
wr=h32(W);hr=h32_both(H[None]);perm=mx.argsort(-mx.diagonal(hr[0]));inv=mx.argsort(perm);hp=hr[:,perm][:,:,perm];c,sc=gptq_encode(wr[...,perm],hp,2);pk=pack_bitstream(c[...,inv],2);cc=unpack_bitstream(pk,2,128);dd=h32(dequant(cc,sc,2));e2=float(mx.sum(hweighted(dd-W,H[None]))/mx.sum(hweighted(W,H[None])))
assert D.shape==W.shape and dd.shape==W.shape
assert np.isfinite(np.array(D)).all() and np.isfinite(np.array(dd)).all()
assert 0<e4<.04 and 0<e2<.5
r={'fixture':'2x64x128 random W; correlated 2048-row activation covariance','affine4_H_weighted_relative_error':e4,'jangh2_H_weighted_relative_error':e2,'packing':'passed4/8 native affine packing; JANGH2 packed/reconstructed','scope':'synthetic math/ABI only; no model quality evidence'}
(ROOT/'quant-math-check.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
