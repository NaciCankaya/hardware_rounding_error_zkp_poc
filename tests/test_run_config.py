"""Reusing run directories and reporting the benchmark of the current request."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from poc import cli, decode_protocol as DP, protocol as P  # noqa: E402


def test_all_merges_overrides_before_loading_model(tmp_path, monkeypatch, capsys):
    P.init(tmp_path, seq_len=500, text_offset=123, weights_dir=str(tmp_path / "missing"))
    monkeypatch.setattr(sys, "argv", ["poc", "all", str(tmp_path), "--set", "seq_len=4096", "--set", "n_tokens=1"])
    with pytest.raises(FileNotFoundError, match="commit-weights"):
        cli.main()
    cfg = P.load(tmp_path, "config.json")
    assert (cfg["seq_len"], cfg["n_tokens"], cfg["text_offset"]) == (4096, 1, 123)
    assert '"seq_len": 4096' in capsys.readouterr().out


@pytest.mark.parametrize("phase,setting", [("serve", "seq_len=500"), ("all", "seq_lenght=500")])
def test_unused_overrides_are_errors(tmp_path, monkeypatch, phase, setting):
    monkeypatch.setattr(sys, "argv", ["poc", phase, str(tmp_path), "--set", setting])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert not (tmp_path / "public" / "config.json").exists()



@pytest.mark.parametrize("decode", [False, True])
def test_zk_settings_accepted(tmp_path, monkeypatch, decode):
    """zk_caps and zk_bundle have no default but are settings of both protocols (poc/zk.py)."""
    argv = ["poc", "init", str(tmp_path), "--set", 'zk_caps={"gate": 16}', "--set", 'zk_bundle={"rows": 0, "parts": 1}']
    monkeypatch.setattr(sys, "argv", argv + (["--decode"] if decode else []))
    cli.main()
    cfg = P.load(tmp_path, "config.json")
    assert cfg["zk_caps"] == {"gate": 16} and cfg["zk_bundle"] == {"rows": 0, "parts": 1}

@pytest.mark.parametrize("protocol,served,timing", [
    (P, {"root": "r1", "r0_root": "r0"}, {"root": "r1", "prior_request": {"root": "r0"}}),
    (DP, {"sequences": [{"root": "a"}, {"root": "b"}]}, {"roots": ["a", "b"]}),
])
def test_benchmarks_follow_request(tmp_path, protocol, served, timing):
    protocol.init(tmp_path)
    served["hash_gpu_bytes_per_second"] = 1
    timing["hash_gpu_bytes_per_second"] = 2
    P._dump(tmp_path, "round1.json", served)
    P._dump(tmp_path, "benchmark.json", timing)
    assert P.gpu_hash_rate(tmp_path) == 2
    P._dump(tmp_path, "round1.json", served)
    assert not (tmp_path / "public" / "benchmark.json").exists()
    if protocol is P:
        timing.update(same_root_as_served=True, prior_request={"root": "other"})
    else:
        timing.update(same_roots_as_served=True, roots=["b", "a"])
    P._dump(tmp_path, "benchmark.json", timing)
    assert P.current_benchmark(tmp_path) is None
    assert P.gpu_hash_rate(tmp_path) == 1
    protocol.init(tmp_path)
    assert not (tmp_path / "public" / "benchmark.json").exists()
