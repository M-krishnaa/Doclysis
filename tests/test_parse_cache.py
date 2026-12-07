"""Parse cache: per user, by content hash, removed with its document (Step 1e)."""

from docylsis.config import get_settings
from docylsis.ingestion import parse_cache
from docylsis.ingestion.parse import Block

BLOCKS = [Block(1, "text", "Corio pays a fee."), Block(2, "table", "| a | b |")]
H = "a" * 64


def test_roundtrip_and_per_user():
    d = get_settings().cache_dir
    assert parse_cache.load(d, "user_a", H) is None
    parse_cache.save(d, "user_a", H, BLOCKS)
    assert parse_cache.load(d, "user_a", H) == BLOCKS
    assert parse_cache.load(d, "user_b", H) is None          # same file, other user: miss


def test_corrupt_entry_is_a_miss_and_removed():
    d = get_settings().cache_dir
    parse_cache.save(d, "user_a", H, BLOCKS)
    path = parse_cache.entry_path(d, "user_a", H)
    path.write_text("{not json", encoding="utf-8")
    assert parse_cache.load(d, "user_a", H) is None and not path.exists()


def test_parser_tag_in_name_and_remove_all_tags():
    d = get_settings().cache_dir
    parse_cache.save(d, "user_a", H, BLOCKS)
    assert parse_cache.PARSER_TAG in parse_cache.entry_path(d, "user_a", H).name
    (d / "user_a" / f"{H}.docling-0.0.1-ocr0.json").write_text("[]")  # entry from an older Docling
    assert parse_cache.remove(d, "user_a", H) == 2
    assert parse_cache.remove(d, "user_a", H) == 0
