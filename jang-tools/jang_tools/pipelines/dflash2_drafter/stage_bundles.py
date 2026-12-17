"""Build verified local candidate views and explicit upload overlays; no write API."""
import hashlib
import json
import shutil
import struct
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi

BASE = Path('/Volumes/EricMLWork/models')
STAGE = BASE / '_staging/ornith122b-dflash2-20261020'
SOURCE = BASE / 'sources/Ornith-1.5-122B-DFlash2-a5ed7396'
DOC = Path(__file__).resolve().parent
REVISIONS = {
    'Ornith-1.5-122B-JANG_4M': '59df420b0da0a728d730035cf73e8440d8e26d6d',
    'Ornith-1.5-122B-JANGH2': 'ca91166db7544cdd7accb414a0c7a8f5a2c6ecb9',
}


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(repo, rev, name):
    return urllib.request.urlopen(f'https://huggingface.co/{repo}/resolve/{rev}/{name}').read()


def main():
    api = HfApi(token=False)
    report = {'upload': 'NOT AUTHORIZED; no upload function exists in this script',
              'generation': 'DEFERRED to separate DFlash speedup agent by Eric; no target model loaded',
              'osaurus_version_status': 'PROVISIONAL: finalize versions after runtime/speedup qualification',
              'bundles': {}}
    conversion = json.loads((STAGE / 'drafter-q8/conversion-report.json').read_text())
    license_text = urllib.request.urlopen('https://www.apache.org/licenses/LICENSE-2.0.txt').read()
    for name, revision in REVISIONS.items():
        repo = 'OsaurusAI/' + name
        local = BASE / 'OsaurusAI' / name
        overlay = STAGE / 'overlays' / name
        view = STAGE / 'bundles' / name
        overlay.mkdir(parents=True, exist_ok=True)
        view.mkdir(parents=True, exist_ok=True)
        info = api.model_info(repo, revision=revision, files_metadata=True)
        receipts = []
        # The candidate uses pinned Hub metadata, not stale local sidecars.
        for entry in info.siblings:
            dst = view / entry.rfilename
            if entry.rfilename.startswith('model-') and entry.rfilename.endswith('.safetensors'):
                src = local / entry.rfilename
                assert src.stat().st_size == entry.size, src
                actual = sha(src)
                assert actual == entry.lfs.sha256, (src, actual)
                if not dst.is_symlink():
                    dst.symlink_to(src)
                assert dst.resolve() == src.resolve()
                receipts.append({'file': entry.rfilename, 'bytes': entry.size, 'sha256': actual})
                print(name, entry.rfilename, 'SHA256 PASS', flush=True)
            else:
                dst.write_bytes(read(repo, revision, entry.rfilename))
                if entry.lfs:
                    assert sha(dst) == entry.lfs.sha256
        index = json.loads((view / 'model.safetensors.index.json').read_text())
        assert all((view / x).exists() for x in set(index['weight_map'].values()))
        target = json.loads((view / 'config.json').read_text())
        target = target.get('text_config', target)
        draft = json.loads((STAGE / 'drafter-q8/config.json').read_text())
        for key in ['hidden_size', 'vocab_size']:
            assert target[key] == draft[key], key
        assert target['num_hidden_layers'] == draft['num_target_layers'] == 48
        assert max(draft['dflash_config']['target_layer_ids']) < 48
        assert draft['dflash_config']['mask_token_id'] < target['vocab_size']
        tokenizer = json.loads((view / 'tokenizer.json').read_text())
        mask = draft['dflash_config']['mask_token_id']
        mask_entries = [x for x in tokenizer['added_tokens'] if x['id'] == mask]
        # A diffusion mask can be a padded embedding row with no decoded text.
        # Validate actual embedding capacity, rather than requiring a tokenizer spelling.
        embeddings = [k for k in index['weight_map'] if k.endswith('embed_tokens.weight')]
        assert len(embeddings) == 1, embeddings
        with (view / index['weight_map'][embeddings[0]]).open('rb') as f:
            header_size = struct.unpack('<Q', f.read(8))[0]
            header = json.loads(f.read(header_size))
        embedding_rows = header[embeddings[0]]['shape'][0]
        assert embedding_rows == target['vocab_size'] and 0 <= mask < embedding_rows
        mask_evidence = {'id': mask, 'embedding_rows': embedding_rows,
                         'tokenizer_entries': mask_entries,
                         'note': 'Diffusion mask uses a valid padded embedding row; no textual token required.'}
        print(name, 'mask row', mask_evidence, flush=True)
        for key in ['chat_template.jinja', 'tokenizer.json', 'tokenizer_config.json',
                    'generation_config.json', 'config.json', 'model.safetensors.index.json',
                    'vmlx_mtp_proposal_head.json']:
            assert (view / key).read_bytes() == read(repo, revision, key), key
        draftdir = overlay / 'dflash2'
        draftdir.mkdir()
        for filename in ['config.json', 'model.safetensors']:
            shutil.copy2(STAGE / 'drafter-q8' / filename, draftdir / filename)
        (draftdir / 'LICENSE').write_bytes(license_text)
        (draftdir / 'SOURCE_README.md').write_bytes((SOURCE / 'README.md').read_bytes())
        provenance = {k: conversion[k] for k in ['source', 'revision', 'source_sha256',
                                               'selected', 'weight_sha256', 'weight_bytes']}
        provenance.update({'license': 'Apache-2.0', 'target': 'ornith-ai/Ornith-1.5-122B',
                           'retained_bf16': 'selector/codebooks, norms, convolution base kernels',
                           'quantization': {'mode': 'affine', 'bits': 8, 'group_size': 32,
                                            'scale_dtype': 'float16'}})
        (draftdir / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
        osaurus = json.loads((view / 'osaurus.json').read_text())
        assert osaurus == {'required_osaurus_version': '0.25.24', 'model_version': '1'}
        osaurus['model_version'] = '2'
        (overlay / 'osaurus.json').write_text(json.dumps(osaurus, indent=2) + '\n')
        jang = json.loads((view / 'jang_config.json').read_text())
        jang['drafter'] = {'type': 'dflash2', 'path': 'dflash2/',
                           'source': provenance['source'], 'revision': provenance['revision'],
                           'license': 'Apache-2.0', 'quantization': provenance['quantization']}
        (overlay / 'jang_config.json').write_text(json.dumps(jang, indent=2) + '\n')
        card = (view / 'README.md').read_text()
        addition = '''
## Bundled DFlash 2 drafter

This update includes the [Ornith 122B DFlash 2 draft model](https://huggingface.co/incoai/Ornith-1.5-122B-DFlash2)
in `dflash2/` under Apache-2.0. It adds approximately 1.16 GB. The target weights,
tokenizer, chat template and generation defaults are unchanged.

The draft uses affine 8-bit weights with groups of 32 and float16 scales and biases.
The candidate selector and its codebooks, normalization weights and convolution base
kernels retain the source BF16 values. It is trained for blocks of 16 and reads target
layers 1, 7, 14, 20, 26, 32, 39 and 45. The runtime selects the verification width.

In Osaurus, the bundled draft is discovered when speculative decoding is enabled and
replaces native MTP for that request. Turning speculative decoding off uses ordinary
decoding. The draft is not a standalone language model. Its upstream GPU results are
not Apple Silicon measurements; this update makes no local speedup claim.

'''
        assert '## Bundled DFlash 2 drafter' not in card
        # Keep frontmatter and existing card content intact.
        card += '\n' + addition
        (overlay / 'README.md').write_text(card)
        for changed in ['osaurus.json', 'jang_config.json', 'README.md']:
            (view / changed).unlink()
            (view / changed).symlink_to(overlay / changed)
        # Foundation's header enumerator does not traverse a symlink used as
        # its root directory. Keep the discovery directory real; link files.
        viewdraft = view / 'dflash2'
        viewdraft.mkdir()
        for file in draftdir.iterdir():
            (viewdraft / file.name).symlink_to(file)
        files = {str(p.relative_to(overlay)): {'bytes': p.stat().st_size, 'sha256': sha(p)}
                 for p in sorted(overlay.rglob('*')) if p.is_file()}
        report['bundles'][repo] = {'baseline_revision': revision, 'overlay': str(overlay),
                                    'candidate_view': str(view), 'target_shards': receipts,
                                    'mask_token': mask_evidence, 'upload_allowlist': files,
                                    'osaurus': osaurus}
        (DOC / 'staging-manifest.json').write_text(json.dumps(report, indent=2) + '\n')
        print(name, 'STAGED', flush=True)


if __name__ == '__main__':
    main()
