"""Small CPU fixtures for mixed affine serialization and shared-head basis."""
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import mlx.core as mx
import numpy as np

from jang_tools.k2_horizon.convert import main


class K2AffineProfileTests(unittest.TestCase):
    def test_group_overrides_and_dflash_head_basis(self):
        with tempfile.TemporaryDirectory() as td, mx.stream(mx.cpu):
            root = Path(td)
            src, cap, out = (root / name for name in ('source', 'capture', 'bundle'))
            src.mkdir(); cap.mkdir()
            cfg = {'model_type':'k2_horizon','tie_word_embeddings':False,'hidden_act':'silu',
                   'num_hidden_layers':2,'num_experts':0,'query_key_norm':False,'layernorm_num_groups':4}
            (src/'config.json').write_text(json.dumps(cfg))
            (src/'generation_config.json').write_text(json.dumps({'eos_token_id':[1,250019]}))
            rng = np.random.default_rng(7)
            weights = {}
            stats, hess = {}, {}
            def weight(key, shape):
                weights[key] = mx.array(rng.normal(size=shape).astype(np.float32)).astype(mx.bfloat16)
            for layer in range(2):
                prefix = f'model.layers.{layer}'
                for norm in ['input_layernorm','post_attention_layernorm']:
                    weight(f'{prefix}.{norm}.weight',(128,))
                for name in ['q_proj','k_proj','v_proj','o_proj']:
                    weight(f'{prefix}.self_attn.{name}.weight',(128,128))
                for name in ['gate_proj','up_proj']:
                    weight(f'{prefix}.mlp.{name}.weight',(256,128))
                weight(f'{prefix}.mlp.down_proj.weight',(128,256))
                for group, width in [('attn_in',128),('o_in',128),('ffn_in',128),('down_in',256)]:
                    key=f'layers.{layer}.{group}'
                    stats[key+'.absmax']=mx.array(np.linspace(1,3,width).astype(np.float32))
                    hess[key+'.H']=mx.eye(width)
            weight('model.norm.weight',(128,))
            weight('model.embed_tokens.weight',(256,128))
            weight('lm_head.weight',(256,128))
            stats['lm_head_in.absmax']=mx.array(np.linspace(1,3,128).astype(np.float32))
            hess['lm_head_in.H']=mx.eye(128)
            mx.save_safetensors(str(src/'model-00001-of-00001.safetensors'),weights)
            mx.save_safetensors(str(cap/'stats.safetensors'),stats)
            mx.save_safetensors(str(cap/'hessians.safetensors'),hess)
            # Production's Metal numerical smoke is separately run by every real
            # conversion. This CPU fixture isolates serialization and fold policy.
            with patch('jang_tools.k2_horizon.convert.pack_self_test'), patch('jang_tools.k2_horizon.convert.scale_dtype_self_test'):
                main([str(src),str(out),'--profile','JANG_A8M4','--calib',str(cap),
                      '--affine-group-size','128','--preserve-head-basis','--output-row-chunk','64',
                      '--affine-override','model.layers.1.mlp.down_proj:8:64',
                      '--source-repo','fixture@fixed'])
            actual={}
            for shard in out.glob('model-*.safetensors'):
                actual.update(mx.load(str(shard)))
            config=json.loads((out/'config.json').read_text())
            q=config['quantization']
            self.assertTrue(bool(mx.all(actual['model.norm.weight']==weights['model.norm.weight'])))
            for key, entry in q.items():
                if not isinstance(entry,dict):
                    continue
                packed,scales=actual[key+'.weight'],actual[key+'.scales']
                measured=packed.shape[-1]*32//(scales.shape[-1]*entry['group_size'])
                self.assertEqual(measured,entry['bits'])
                self.assertEqual(scales.dtype,mx.bfloat16)
                expected=8 if '.self_attn.' in key or key in ['lm_head','model.embed_tokens','model.layers.1.mlp.down_proj'] else 4
                self.assertEqual(entry['bits'],expected)
                self.assertEqual(entry['mode'],'affine')
            self.assertEqual(q['model.layers.1.mlp.down_proj']['group_size'],64)
            jc=json.loads((out/'jang_config.json').read_text())
            self.assertTrue(jc['quantization_summary']['awq']['shared_head_basis_preserved'])
            self.assertNotIn('model.norm -> lm_head',jc['quantization_summary']['awq']['fold_sites'])
            self.assertEqual(jc['quantization_summary']['awq']['norms_moved'],4)
            self.assertFalse(any('tq2' in name for name in actual))


if __name__=='__main__':
    unittest.main()
