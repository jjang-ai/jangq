"""Install only prepared draft files, atomically; preserve root metadata/versions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def files(directory):
    return {p.name: {'sha256': digest(p), 'bytes': p.stat().st_size}
            for p in directory.iterdir() if p.is_file()}


def root_metadata(bundle):
    return {p.name: digest(p) for p in bundle.iterdir()
            if p.is_file() and not p.name.endswith('.safetensors')}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--expected', type=Path, required=True)
    ap.add_argument('--bundles', type=Path, nargs='+', required=True)
    args = ap.parse_args()
    expected = json.loads(args.expected.read_text())
    assert files(args.source) == expected, 'Transferred draft differs from prepared source'
    draft = json.loads((args.source / 'config.json').read_text())
    records = {}
    for bundle in args.bundles:
        before = root_metadata(bundle)
        config = json.loads((bundle / 'config.json').read_text())
        config = config.get('text_config', config)
        assert config['hidden_size'] == draft['hidden_size'] == 3072
        assert config['vocab_size'] == draft['vocab_size'] == 248320
        assert config['num_hidden_layers'] == draft['num_target_layers'] == 48
        dest = bundle / 'dflash2'
        if dest.exists():
            assert dest.is_dir() and not dest.is_symlink()
            assert files(dest) == expected, 'Existing draft differs; refusing overwrite'
        else:
            temporary = bundle.parent / ('.' + bundle.name + '.dflash2-preparing-20261020')
            assert not temporary.exists(), temporary
            shutil.copytree(args.source, temporary)
            assert files(temporary) == expected
            # Recheck after copying so a concurrent installer is never overwritten.
            assert not dest.exists(), 'Destination appeared during copy'
            os.rename(temporary, dest)
        actual = files(dest)
        assert actual == expected
        after = root_metadata(bundle)
        assert before == after, 'Root metadata changed concurrently'
        records[bundle.name] = {'bundle': str(bundle), 'draft_files': actual,
                                'root_metadata_before': before, 'root_metadata_after': after,
                                'root_metadata_unchanged': True,
                                'generation': 'NOT RUN; separate runtime/speed task'}
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    main()
