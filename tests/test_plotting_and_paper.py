"""Acceptance checks for the Phase 3 launcher and local paper outputs."""

import json
from pathlib import Path
import re
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
MODELS = (
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3-4B",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
)
FIGURES = (
    "belief_volatility_deciles", "pareto_and_ci", "passk_audit", "vllm_dual_mode", "rlvr_diagnostics",
)
TABLES = ("stage_a_table", "vllm_audit_table", "rlvr_summary_table")


def test_stage_a_colab_notebook():
    path = ROOT / "notebooks/phase3_colab_stage_a.ipynb"
    with path.open(encoding="utf-8") as stream:
        notebook = json.load(stream)
    assert notebook["nbformat"] == 4
    cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    code = "\n".join(cells)
    for number, cell in enumerate(cells, 1):
        compile(cell, f"{path.name}:cell{number}", "exec")
    assert "Qwen2.5-Math-1.5B" not in path.read_text(encoding="utf-8")
    assert all(model in code for model in MODELS)
    assert 'gate["gate2"] == "GO"' in code
    assert 'gate.get("synthetic") is False' in code
    assert code.index('gate["gate2"] == "GO"') < code.index("scripts/colab_collect_traces.py")
    assert '"--shard-size", "50"' in code
    assert '"0.50,0.60,0.70"' in code

    gate_code = next(cell for cell in cells if 'gate["gate2"]' in cell)
    namespace = {}
    exec(compile(gate_code, path.name, "exec"), namespace)
    check = namespace["require_measured_go"]
    check({"gate2": "GO", "synthetic": False})
    for payload in ({}, {"gate2": "NO-GO", "synthetic": False}, {"gate2": "GO", "synthetic": True}):
        with pytest.raises(RuntimeError, match="Gate 2"):
            check(payload)

    try:
        import nbformat
    except ImportError:
        return
    nbformat.validate(nbformat.read(path, as_version=4))


def test_synthetic_paper_artifacts(tmp_path):
    figures, tables = tmp_path / "figures", tmp_path / "tables"
    subprocess.run(
        [sys.executable, "scripts/generate_paper_figures.py", "--dry-run-synthetic",
         "--figures-dir", str(figures), "--tables-dir", str(tables)],
        cwd=ROOT, check=True,
    )
    assert {p.name for p in figures.iterdir()} == {
        f"{stem}.{ext}" for stem in FIGURES for ext in ("pdf", "png")
    }
    for name in FIGURES:
        assert (figures / f"{name}.pdf").read_bytes().startswith(b"%PDF-")
        assert (figures / f"{name}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert {p.name for p in tables.iterdir()} == {f"{name}.tex" for name in TABLES}
    for name in TABLES:
        body = (tables / f"{name}.tex").read_text(encoding="utf-8")
        assert body.startswith("% SYNTHETIC DRY-RUN DATA")
        assert all(rule in body for rule in (r"\toprule", r"\midrule", r"\bottomrule"))
    stage = (tables / "stage_a_table.tex").read_text(encoding="utf-8")
    assert r"synthetic\_Qwen3" in stage
    assert stage.count(r"SmartMix &") == 3

    # The measured plotting path must also read the notebook wrapper, including failed modes.
    from uac.plotting.latex_tables import export_vllm_audit_table

    mode = {"concurrency": 8, "parity": {"matched_surviving_count": 4, "eps_fp": 0.25,
           "certified_exact": False}, "runtime": {"speedup_vs_full": 1.5}}
    audit = {"synthetic": False, "modes": {
        "certified_exact": {"status": "FAILED", "exit_code": 1},
        "fast_stock": {"status": "COMPLETED", "synthetic": False, "fast_stock": [mode]},
    }}
    target = tmp_path / "audit.tex"
    export_vllm_audit_table(audit, target)
    measured = target.read_text(encoding="utf-8")
    assert "Stock Fast & 8 & 1.50 & 25.00 & 4 & No" in measured
    assert r"FAILED" in measured and "SYNTHETIC" not in measured


def test_tex_structure_and_bibliography():
    paper = ROOT / "paper"
    assert (paper / "main.tex").is_file()
    assert (paper / "tables/.gitkeep").is_file()
    assert r"\TBD{" in (paper / "sections/experiments.tex").read_text(encoding="utf-8")
    bib = (paper / "references.bib").read_text(encoding="utf-8")
    entries = re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib)
    keys = set(entries)
    assert len(entries) == len(keys)
    required_ids = (
        "2611.34746", "2610.30450", "2403.03208", "2505.18000", "2603.27414", "2605.08429",
        "2609.02783", "2511.04689", "2504.15895", "2510.10103", "2610.32431", "2603.04135",
        "2506.15050", "2509.18521", "2509.21009", "2505.07686", "2607.23364", "2610.40945",
    )
    assert all(f"{{{arxiv_id}}}" in bib for arxiv_id in required_ids)
    cited = set()
    for path in sorted(paper.rglob("*.tex")):
        source = re.sub(r"(?<!\\)%[^\n]*", "", path.read_text(encoding="utf-8"))
        stack = []
        for op, name in re.findall(r"\\(begin|end)\{([^{}]+)\}", source):
            if op == "begin":
                stack.append(name)
            else:
                assert stack and stack.pop() == name, (path, name)
        assert not stack, (path, stack)
        for group in re.findall(r"\\cite[pt]?(?:\[[^\]]*\]){0,2}\{([^{}]+)\}", source):
            cited.update(key.strip() for key in group.split(","))
    assert cited
    assert not cited - keys