"""marker liveness heartbeat, offline model loading, and model provenance.

marker 2 / surya 0.22 (installed 2026-09-21) OCRs through a spawned
llama-server and no longer prints progress bars for recognition or layout, so
an hour-long conversion logged ~1 KB and a hung run looked like a working one.
These tests pin the three fixes from 2026-12-14:

* a heartbeat line while marker is quiet, carrying CPU across marker's whole
  process tree (llama-server does the work, so marker's own CPU understates it);
* HF_HUB_OFFLINE=1 for the marker subprocess, with one online retry when a
  model is genuinely not cached yet;
* the Hugging Face model revisions and marker/surya versions in the sidecar.

The heartbeat tests spawn real (tiny, silent) Python processes: a fake Popen
has no process tree, and the tree walk is the part most likely to be wrong.
"""

import json
import os
import sys
import threading

import pytest

import convert
from tests import fixtures


# --- heartbeat --------------------------------------------------------------

SILENT_TREE = (
    "import subprocess, sys, time\n"
    "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(1.6)'])\n"
    "time.sleep(1.6)\n"
    "child.wait()\n"
)

CHATTY = (
    "import sys, time\n"
    "for i in range(16):\n"
    "    print('page', i, flush=True)\n"
    "    time.sleep(0.1)\n"
)


def _heartbeats(text):
    return [l for l in text.splitlines() if "[heartbeat]" in l]


def test_quiet_marker_gets_heartbeats_with_tree_cpu(monkeypatch, capsys):
    monkeypatch.setenv(convert.MARKER_HEARTBEAT_ENV, "0.4")
    rc, _tail, miss = convert._run_marker_once(
        [sys.executable, "-c", SILENT_TREE], dict(os.environ), threading.Lock())
    out = capsys.readouterr().out
    assert rc == 0 and not miss
    beats = _heartbeats(out)
    assert beats, f"no heartbeat during 1.6s of silence:\n{out}"
    # marker plus the child it spawned: the walk must reach descendants.
    assert any("across 2 process(es)" in b for b in beats), beats
    assert "marker exited 0 after" in out


def test_steady_output_suppresses_heartbeats(monkeypatch, capsys):
    monkeypatch.setenv(convert.MARKER_HEARTBEAT_ENV, "0.5")
    rc, tail, _ = convert._run_marker_once(
        [sys.executable, "-c", CHATTY], dict(os.environ), threading.Lock())
    out = capsys.readouterr().out
    assert rc == 0
    assert "page 15" in out and len(tail) == 16
    assert _heartbeats(out) == [], out


def test_zero_interval_disables_heartbeat(monkeypatch, capsys):
    monkeypatch.setenv(convert.MARKER_HEARTBEAT_ENV, "0")
    convert._run_marker_once(
        [sys.executable, "-c", "import time; time.sleep(0.5)"],
        dict(os.environ), threading.Lock())
    assert _heartbeats(capsys.readouterr().out) == []


@pytest.mark.parametrize("raw, want", [
    ("", 120), ("30", 30.0), ("0", 0.0), ("-5", 0.0), ("soon", 120),
])
def test_heartbeat_interval_parsing(monkeypatch, raw, want):
    monkeypatch.setenv(convert.MARKER_HEARTBEAT_ENV, raw)
    assert convert._heartbeat_interval() == want


@pytest.mark.parametrize("text, want", [
    ("2:22.44", 142.44),          # macOS
    ("125:03.21", 7503.21),       # macOS, minutes unbounded
    ("01:02:03", 3723.0),         # procps
    ("1-00:00:01", 86401.0),      # procps with days
    ("", None), ("abc", None), ("x-1:00", None),
])
def test_parse_ps_time(text, want):
    got = convert._parse_ps_time(text)
    assert got == pytest.approx(want) if want is not None else got is None


def test_process_tree_cpu_on_self_and_on_a_gone_pid():
    tree = convert._process_tree_cpu(os.getpid())
    assert tree is not None and tree[0] >= 0 and tree[1] >= 1
    assert convert._process_tree_cpu(None) is None
    assert convert._process_tree_cpu(2 ** 22 + 12345) is None


# --- HF offline ---------------------------------------------------------------

def test_marker_env_imposes_offline_only_when_unset(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    env, imposed = convert._marker_env()
    assert env["HF_HUB_OFFLINE"] == "1" and imposed
    assert "HF_HUB_OFFLINE" not in os.environ   # the parent is untouched
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    env, imposed = convert._marker_env()
    assert env["HF_HUB_OFFLINE"] == "0" and not imposed


class _Proc:
    def __init__(self, lines, rc):
        self.stdout = iter(lines)
        self._rc = rc

    def wait(self):
        return self._rc


def _patch_offline_aware(monkeypatch, calls, fail_lines):
    """Marker that fails with `fail_lines` while offline, succeeds online."""
    fixtures.patch_marker(monkeypatch, convert)
    succeed = convert.subprocess.Popen

    def popen(cmd, *a, **k):
        if "--output_dir" not in cmd:      # page-count / memory probes
            return succeed(cmd, *a, **k)
        env = k.get("env") or {}
        calls.append(dict(env))
        if env.get("HF_HUB_OFFLINE") == "1":
            return _Proc(fail_lines, 1)
        return succeed(cmd, *a, **k)

    monkeypatch.setattr(convert.subprocess, "Popen", popen)


def test_offline_cache_miss_retries_once_online(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty-cache"))
    calls = []
    _patch_offline_aware(monkeypatch, calls, [
        "Traceback (most recent call last):\n",
        "huggingface_hub.errors.LocalEntryNotFoundError: Cannot find the "
        "requested files in the disk cache and outgoing traffic has been disabled.\n",
    ])
    pdf = fixtures.build_text_pdf(tmp_path, pages=1)
    out = tmp_path / "out"
    out.mkdir()
    report = convert.convert_with_marker(pdf, out)
    assert len(calls) == 2
    assert calls[0]["HF_HUB_OFFLINE"] == "1"
    assert "HF_HUB_OFFLINE" not in calls[1]
    assert report.hf_hub_offline is False
    assert "retrying once with Hugging Face downloads allowed" in capsys.readouterr().out


def test_unrelated_failure_is_not_retried(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    calls = []
    _patch_offline_aware(monkeypatch, calls, ["RuntimeError: llama-server died\n"])
    pdf = fixtures.build_text_pdf(tmp_path, pages=1)
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(convert.ConversionError, match="llama-server died"):
        convert.convert_with_marker(pdf, out)
    assert len(calls) == 1


def test_callers_own_offline_setting_is_never_overridden(tmp_path, monkeypatch):
    # The caller asked for offline; a cache miss is then their failure to see,
    # not something to paper over by going online behind their back.
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    calls = []
    _patch_offline_aware(monkeypatch, calls, ["LocalEntryNotFoundError: nope\n"])
    pdf = fixtures.build_text_pdf(tmp_path, pages=1)
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(convert.ConversionError):
        convert.convert_with_marker(pdf, out)
    assert len(calls) == 1


# --- provenance in the sidecar ------------------------------------------------

def _ref(cache, repo_dir, commit):
    ref = cache / repo_dir / "refs" / "main"
    ref.parent.mkdir(parents=True)
    ref.write_text(commit + "\n", encoding="utf-8")


def test_sidecar_records_offline_mode_and_model_revisions(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    cache = tmp_path / "hub"
    _ref(cache, "models--datalab-to--surya-ocr-2-gguf", "9e84705e")
    _ref(cache, "models--datalab-to--surya_layout2", "1234abcd")
    _ref(cache, "models--someone-else--unrelated", "ffff")
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    seen = []
    fixtures.patch_marker(monkeypatch, convert)
    inner = convert.subprocess.Popen

    def popen(cmd, *a, **k):
        if "--output_dir" in cmd:
            seen.append(k.get("env", {}).get("HF_HUB_OFFLINE"))
        return inner(cmd, *a, **k)

    monkeypatch.setattr(convert.subprocess, "Popen", popen)
    pdf = fixtures.build_text_pdf(tmp_path, pages=1)
    out = tmp_path / "out"
    out.mkdir()
    report = convert.convert_with_marker(pdf, out)
    assert seen == ["1"]
    sidecar = json.loads((out / f"{pdf.stem}.report.json").read_text())
    assert sidecar["hf_hub_offline"] is True
    assert sidecar["model_revisions"] == {
        "datalab-to/surya-ocr-2-gguf": "9e84705e",
        "datalab-to/surya_layout2": "1234abcd",
    }
    assert report.model_revisions == sidecar["model_revisions"]
    assert isinstance(sidecar["backend_versions"], dict)


def test_hf_cache_dir_precedence(monkeypatch, tmp_path):
    for var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(var, raising=False)
    assert convert._hf_hub_cache_dir() == convert.Path.home() / ".cache/huggingface/hub"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert convert._hf_hub_cache_dir() == tmp_path / "xdg/huggingface/hub"
    monkeypatch.setenv("HF_HOME", str(tmp_path / "home"))
    assert convert._hf_hub_cache_dir() == tmp_path / "home/hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "direct"))
    assert convert._hf_hub_cache_dir() == tmp_path / "direct"


def test_model_revisions_tolerates_a_missing_cache(tmp_path):
    assert convert._marker_model_revisions(tmp_path / "nope") == {}


def test_package_versions_read_from_the_venv(tmp_path):
    site = tmp_path / "venv/lib/python3.12/site-packages"
    for dist, version in (("marker_pdf", "2.0.3"), ("surya_ocr", "0.22.1")):
        meta = site / f"{dist}-{version}.dist-info" / "METADATA"
        meta.parent.mkdir(parents=True)
        meta.write_text(f"Metadata-Version: 2.1\nName: x\nVersion: {version}\n")
    interp = tmp_path / "venv/bin/python3.12"
    assert convert._marker_package_versions(str(interp)) == {
        "marker-pdf": "2.0.3", "surya-ocr": "0.22.1"}
    assert convert._marker_package_versions(None) == {}
    assert convert._marker_package_versions(str(tmp_path / "bare/bin/python")) == {}
