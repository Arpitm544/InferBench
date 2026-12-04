"""Check the lightweight entry point, resource gate, and matched generation."""
import argparse
from unittest.mock import patch

import pytest

from inferbench import compare


def test_preview_never_imports_torch(tmp_path):
    import os
    import subprocess
    import sys

    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    code = (
        "import sys; from inferbench.cli import main; "
        "assert main(['compare']) == 0; "
        "assert 'torch' not in sys.modules; assert 'mlx.core' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=10)


def test_low_memory_defers_before_starting_worker(tmp_path):
    with patch.object(compare, "available_gib", return_value=1.5), patch.object(
        compare.subprocess, "Popen"
    ) as popen:
        assert compare.main(["--execute", "--output", str(tmp_path / "run.json")]) == 2
    popen.assert_not_called()
    assert not (tmp_path / "run.json").exists()


def test_parent_stops_worker_when_memory_drops(tmp_path):
    from unittest.mock import MagicMock

    child = MagicMock()
    child.poll.return_value = None
    child.wait.return_value = -15
    args = compare.build_parser().parse_args(["--output", str(tmp_path / "run.json")])
    with patch.object(compare, "available_gib", side_effect=[4.0, 1.0]), patch.object(
        compare.subprocess, "Popen", return_value=child
    ), patch("psutil.Process"):
        assert compare.supervise(args) == 2
    child.terminate.assert_called_once()
    child.wait.assert_called_once()


@pytest.mark.parametrize("tokens", ["0", "65"])
def test_workload_bounds_reject_invalid_tokens(tokens):
    with pytest.raises(SystemExit):
        compare.main(["--tokens", tokens])


def test_existing_output_is_preserved(tmp_path):
    output = tmp_path / "old.json"
    output.write_text("previous experiment")
    with pytest.raises(SystemExit):
        compare.main(["--output", str(output)])
    assert output.read_text() == "previous experiment"


def test_tiny_model_matches_standard_generate():
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from types import SimpleNamespace
    from test_inference import _DummyTokenizer

    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=16, hidden_size=8, intermediate_size=16,
        num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=2, max_position_embeddings=256,
        eos_token_id=0, pad_token_id=0,
    )).eval()
    tokenizer = _DummyTokenizer()
    tokenizer.bos_token_id = None
    loaded = SimpleNamespace(model=model, tokenizer=tokenizer, device=torch.device("cpu"))
    args = argparse.Namespace(prompt="hello", tokens=4, repeats=2)
    with patch.object(compare.time, "sleep"):
        rows = compare.run_comparison(loaded, args)
    assert len(rows) == 9
    assert sum(not r["warmup"] for r in rows) == 6
    assert all(r["exact_match"] for r in rows)
    assert all(0 < r["generated_tokens"] <= 4 for r in rows)
    assert all(r["elapsed_ms"] > 0 for r in rows)
    assert [r["method"] for r in rows[:3]] != [r["method"] for r in rows[3:6]]
