"""Run marker_single with one guard: a 0-pixel image is dropped, not saved.

    <marker venv python> marker_guarded.py <pdf> --output_dir <dir> [marker flags]

Same arguments and behaviour as `marker_single`, which convert.py ran directly
until 2026-11-10. marker's save_output writes the markdown, then saves every
extracted image with PIL, and PIL refuses to write an image with no pixels
("cannot write empty image as JPEG"). One such image aborted the whole run
after the text was already written, so *Obviously Awesome* failed the same way
on two nights and sat behind a durable retry hold.

An image with zero width or height carries nothing. Dropping it, and every
markdown reference to it, keeps the book convertible without inventing a
figure (a blank placeholder) or leaving a dangling link that mc-wiki's figure
gate would quarantine. Each drop is printed to stderr, so the conversion log
says what happened.

This file is run by the marker venv's interpreter, never imported by
convert.py: the sourceconvert venv does not have marker installed.
"""
from __future__ import annotations

import re
import sys


def drop_empty_images(text: str, images: dict) -> tuple[str, dict, list[str]]:
    """Remove 0-pixel images and their markdown references.

    Returns (text, images, dropped names). Pure: the inputs are not mutated.
    An image object without a usable size is left alone; only a measured zero
    is evidence of emptiness."""
    dropped = []
    for name, img in images.items():
        size = getattr(img, "size", None)
        if isinstance(size, tuple) and len(size) == 2 and (size[0] == 0 or size[1] == 0):
            dropped.append(name)
    if not dropped:
        return text, images, []
    kept = {k: v for k, v in images.items() if k not in dropped}
    for name in dropped:
        # `![alt](name)` and `![alt](name "title")`, wherever marker put them.
        text = re.sub(r'!\[[^\]]*\]\(' + re.escape(name) + r'(?:\s+"[^"]*")?\)', "", text)
    return text, kept, dropped


MODEL_LOAD_PREFIX = "sourceconvert: hf-model "

_SNAPSHOT = re.compile(r"models--(?P<repo>[^/\\]+)[/\\]snapshots[/\\](?P<commit>[0-9a-f]{7,64})(?:[/\\]|$)")


def model_from_path(path) -> tuple[str, str] | None:
    """(repo_id, commit) from a Hugging Face cache path, or None.

    huggingface_hub resolves every download to
    `<cache>/models--<org>--<name>/snapshots/<commit>/...`; the commit in that
    path is the revision actually loaded, whatever `refs/main` says later.
    """
    m = _SNAPSHOT.search(str(path))
    if not m:
        return None
    return m.group("repo").replace("--", "/", 1), m.group("commit")


def record_model_loads(hub) -> None:
    """Wrap the hub's download entry points to print each model this run loads.

    Must run before marker/surya are imported: surya binds
    `from huggingface_hub import hf_hub_download` at import time, so a later
    patch would never be seen. convert.py reads the printed lines into the
    report's `model_revisions`. A failed resolution prints nothing.
    """
    for name in ("hf_hub_download", "snapshot_download"):
        original = getattr(hub, name, None)
        if original is None:
            continue

        def wrapper(*args, __original=original, **kwargs):
            path = __original(*args, **kwargs)
            found = model_from_path(path)
            if found:
                print(f"{MODEL_LOAD_PREFIX}{found[0]} {found[1]}", file=sys.stderr, flush=True)
            return path

        setattr(hub, name, wrapper)


def main() -> int:
    try:
        import huggingface_hub
    except ImportError:
        pass
    else:
        # Before marker: see record_model_loads. huggingface_hub reads its
        # env at import, and marker's convert_single sets none of it (only
        # GRPC/GLOG/MPS variables), so this import changes nothing for marker.
        record_model_loads(huggingface_hub)
    # Importing convert_single first sets marker's own environment (MPS
    # fallback, log levels) before anything else loads, exactly as
    # marker_single does.
    from marker.scripts.convert_single import convert_single_cli
    import marker.output as output

    original = output.text_from_rendered

    def guarded(rendered):
        text, ext, images = original(rendered)
        text, images, dropped = drop_empty_images(text, images or {})
        for name in dropped:
            print(f"sourceconvert: dropped empty (0-pixel) image {name} and its references", file=sys.stderr)
        return text, ext, images

    # save_output looks text_from_rendered up in marker.output at call time.
    output.text_from_rendered = guarded
    sys.argv[0] = "marker_single"
    return convert_single_cli()


if __name__ == "__main__":
    sys.exit(main())
