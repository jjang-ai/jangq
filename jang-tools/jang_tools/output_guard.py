"""Keep a converter from deleting or overwriting its own source."""

import json
from pathlib import Path


def check_output_directory(source: Path, output: Path, *, prestack: bool = False) -> None:
    """Protect the source before a converter cleans, writes or replaces a directory."""
    targets = [output]
    if prestack:
        # The swap removes both of these directories, including any subfolders.
        targets.extend(output.parent / (output.name + suffix)
                       for suffix in (".prestack_tmp", ".per_expert_backup"))
    # Resolve before checking existence: mkdir can create the missing part of new/..
    targets = [path for path in map(Path.resolve, targets) if path.exists()]
    if not targets:
        return

    source = source.resolve()
    if any(source.is_relative_to(path) or source.samefile(path) for path in targets):
        raise ValueError("The output would overwrite the source checkpoint. Choose another directory.")

    # A separate pack below the source is fine unless it contains source files.
    index = source / "model.safetensors.index.json"
    files = {p for p in source.iterdir() if p.is_file()}
    if index.is_file():
        names = json.loads(index.read_text()).get("weight_map", {}).values()
        files.update(source / name for name in set(names))
    for file in files:
        dest = output / file.name
        if dest.is_file() and file.samefile(dest):
            raise ValueError(f"The output shares source file {file.name}. Choose another directory.")
        if any(file.parent.resolve().is_relative_to(path) or file.resolve().is_relative_to(path)
               for path in targets):
            raise ValueError(f"The output contains source file {file.name}. Choose another directory.")
