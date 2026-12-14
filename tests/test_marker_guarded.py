"""marker_guarded.py: a 0-pixel image is dropped with its references, never saved
(*Obviously Awesome*, 2026-10-14/15: `cannot write empty image as JPEG`)."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import marker_guarded as mg  # noqa: E402
import convert  # noqa: E402


class Img:
    def __init__(self, w, h):
        self.size = (w, h)


def test_drops_a_zero_pixel_image_and_every_reference():
    text = 'a ![](_page_3_Picture_1.jpeg) b\n![fig](_page_3_Picture_1.jpeg "t")\n![](_page_4_Picture_2.jpeg)'
    images = {"_page_3_Picture_1.jpeg": Img(0, 12), "_page_4_Picture_2.jpeg": Img(40, 30)}
    out, kept, dropped = mg.drop_empty_images(text, images)
    assert dropped == ["_page_3_Picture_1.jpeg"]
    assert list(kept) == ["_page_4_Picture_2.jpeg"]
    assert "_page_3_Picture_1" not in out and "![](_page_4_Picture_2.jpeg)" in out
    assert len(images) == 2                     # inputs untouched


def test_leaves_real_images_and_unmeasurable_ones_alone():
    text = "![](a.jpeg) ![](b.jpeg)"
    images = {"a.jpeg": Img(1, 1), "b.jpeg": object()}
    assert mg.drop_empty_images(text, images) == (text, images, [])


def test_a_name_that_is_a_prefix_of_another_is_not_confused():
    text = "![](p_1.jpeg) ![](p_1.jpeg.jpeg)"
    out, _kept, dropped = mg.drop_empty_images(text, {"p_1.jpeg": Img(0, 0), "p_1.jpeg.jpeg": Img(5, 5)})
    assert dropped == ["p_1.jpeg"] and out == " ![](p_1.jpeg.jpeg)"


def _stub(tmp_path, monkeypatch, shebang):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    ms = bindir / "marker_single"
    ms.write_text(shebang + "\nprint('x')\n")
    ms.chmod(0o755)
    monkeypatch.setenv("PATH", str(bindir) + os.pathsep + os.environ.get("PATH", ""))


def test_marker_command_runs_the_guard_under_marker_singles_interpreter(tmp_path, monkeypatch):
    _stub(tmp_path, monkeypatch, f"#!{sys.executable}")
    assert convert.marker_command() == [sys.executable, str(ROOT / "marker_guarded.py")]


@pytest.mark.parametrize("shebang", ["#!/nowhere/python3.12", "#!/bin/sh", "#!/usr/bin/env python3", "no shebang"])
def test_marker_command_falls_back_loudly_unless_it_names_a_python(tmp_path, monkeypatch, capsys, shebang):
    _stub(tmp_path, monkeypatch, shebang)
    assert convert.marker_command() == ["marker_single"]
    assert "marker guard unavailable" in capsys.readouterr().out


@pytest.mark.skipif(not (ROOT / ".venv-marker/bin/python").exists(), reason="marker venv not installed")
def test_the_patch_point_exists_in_the_installed_marker():
    """The guard patches marker.output.text_from_rendered; save_output must call it."""
    import inspect
    import subprocess
    code = ("import inspect, marker.output as o; "
            "assert hasattr(o, 'text_from_rendered'); "
            "assert 'text_from_rendered(rendered)' in inspect.getsource(o.save_output)")
    subprocess.run([str(ROOT / ".venv-marker/bin/python"), "-c", code], check=True, timeout=120)


# --- model provenance: what this run actually loaded (2026-12-14) ------------

@pytest.mark.parametrize("path, want", [
    ("/u/.cache/huggingface/hub/models--datalab-to--surya-ocr-2-gguf/snapshots/"
     "9e84705eba309a1db6799078fb55566bade873c2/surya-2.gguf",
     ("datalab-to/surya-ocr-2-gguf", "9e84705eba309a1db6799078fb55566bade873c2")),
    # snapshot_download returns the snapshot directory itself
    ("/c/hub/models--datalab-to--surya_layout2/snapshots/0aee81d5", ("datalab-to/surya_layout2", "0aee81d5")),
    ("/some/local/model.gguf", None),
    ("/c/hub/models--x--y/blobs/abc", None),
])
def test_model_from_path(path, want):
    assert mg.model_from_path(path) == want


def test_record_model_loads_prints_each_resolution(capsys):
    class Hub:
        @staticmethod
        def hf_hub_download(repo_id, filename):
            return f"/c/models--{repo_id.replace('/', '--')}/snapshots/abc1234/{filename}"

        @staticmethod
        def snapshot_download(repo_id, **kw):
            return "/not/a/cache/path"

    mg.record_model_loads(Hub)
    assert Hub.hf_hub_download(repo_id="datalab-to/surya-ocr-2-gguf", filename="m.gguf").endswith("m.gguf")
    assert Hub.snapshot_download("local") == "/not/a/cache/path"
    err = capsys.readouterr().err.splitlines()
    assert err == [f"{mg.MODEL_LOAD_PREFIX}datalab-to/surya-ocr-2-gguf abc1234"]
    # convert.py parses exactly what the guard prints.
    assert mg.MODEL_LOAD_PREFIX == convert.MODEL_LOAD_PREFIX


def test_model_loads_are_recorded_before_surya_binds_the_name():
    # surya does `from huggingface_hub import hf_hub_download` at import, so
    # the wrapper must be installed before marker is imported in main().
    src = (ROOT / "marker_guarded.py").read_text()
    main = src[src.index("def main()"):]
    assert main.index("record_model_loads(") < main.index("from marker.")
