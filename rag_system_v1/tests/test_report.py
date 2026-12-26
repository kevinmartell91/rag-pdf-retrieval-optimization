import yaml

from rag_v1.ingest import PACKAGE_ROOT
from rag_v1.report import FINAL_HELD_OUT, ROWS, main


def test_report_card_has_every_setup_and_the_held_out_row(tmp_path):
    out = tmp_path / "card.md"
    main(["--out", str(out)])
    text = out.read_text()
    for label, *_ in ROWS + [FINAL_HELD_OUT]:
        assert f"| {label} |" in text
    assert text.index(FINAL_HELD_OUT[0]) > text.index(ROWS[-1][0])  # held-out is the last row
    assert "| Faithful |" in text


def test_final_config_matches_the_prompt_file():
    cfg = yaml.safe_load((PACKAGE_ROOT / "config" / "final.yaml").read_text())
    prompt = (PACKAGE_ROOT / cfg["answer"]["prompt_file"]).read_text()
    assert cfg["answer"]["prompt"] == prompt
    assert cfg["answer"]["not_found_sentence"] in prompt
    assert cfg["documents"]["chunking"] == "sections+context" and cfg["search"]["kind"] == "dense"
