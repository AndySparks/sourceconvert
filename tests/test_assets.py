"""Tests for assets.py — image region detection and rendering."""
import fitz
import pytest

import assets
from tests import fixtures


# --- caption regex ---


def test_caption_regex_matches_figure_with_number():
    assert assets.CAPTION_RE.match("Figure 1.1 The quadrant model.")
    assert assets.CAPTION_RE.match("Figure 6.1 Relational activity diagram")
    assert assets.CAPTION_RE.match("FIGURE 3 The outsider CEOs")
    assert assets.CAPTION_RE.match("Exhibit 2.4 Revenue over time")
    assert assets.CAPTION_RE.match("Diagram 5 The loop")


def test_caption_regex_rejects_body_text():
    assert not assets.CAPTION_RE.match("This is about the figure we mentioned.")
    assert not assets.CAPTION_RE.match("As shown above, figure 1.1 is the model.")
    assert not assets.CAPTION_RE.match("Figure")


# --- raster image detection ---


def test_find_raster_regions_finds_embedded_image(tmp_path):
    pdf = fixtures.build_raster_image_pdf(tmp_path)
    with fitz.open(str(pdf)) as doc:
        regions = assets.find_raster_regions(doc[0])
    assert len(regions) >= 1
    # Each region is a fitz.Rect; the embedded image was drawn at (200, 150, 400, 350).
    x0, y0, x1, y1 = regions[0]
    assert 150 <= x0 <= 250
    assert 100 <= y0 <= 200


def test_find_raster_regions_empty_on_text_only_pdf(tmp_path):
    pdf = fixtures.build_text_pdf(tmp_path, pages=1)
    with fitz.open(str(pdf)) as doc:
        regions = assets.find_raster_regions(doc[0])
    assert regions == []


# --- vector drawing detection ---


def test_find_vector_regions_finds_rectangle_cluster(tmp_path):
    """A drawn rectangle on a page should produce exactly one vector region."""
    pdf = fixtures.build_figure_pdf(tmp_path)
    with fitz.open(str(pdf)) as doc:
        regions = assets.find_vector_regions(doc[0])
    assert len(regions) >= 1
    # The rectangle was drawn at (150, 200, 460, 450).
    rect = regions[0]
    assert 140 <= rect.x0 <= 160
    assert 190 <= rect.y0 <= 210
    assert 450 <= rect.x1 <= 470
    assert 440 <= rect.y1 <= 460


def test_find_vector_regions_empty_on_text_only_pdf(tmp_path):
    pdf = fixtures.build_text_pdf(tmp_path, pages=1)
    with fitz.open(str(pdf)) as doc:
        regions = assets.find_vector_regions(doc[0])
    assert regions == []


# --- extract_page_assets end-to-end ---


def test_extract_page_assets_renders_png_and_returns_markdown(tmp_path):
    pdf = fixtures.build_figure_pdf(tmp_path)
    asset_dir = tmp_path / "assets"
    with fitz.open(str(pdf)) as doc:
        results = assets.extract_page_assets(
            doc[0], stem="figure", asset_dir=asset_dir, page_num=1
        )
    assert len(results) >= 1
    rect, md = results[0]

    # Rendered PNG exists on disk.
    assert asset_dir.exists()
    pngs = list(asset_dir.glob("*.png"))
    assert len(pngs) >= 1

    # Markdown is an image reference pointing into the asset dir.
    assert md.startswith("![")
    assert "figure_assets" in md or str(asset_dir.name) in md


def test_extract_page_assets_associates_caption(tmp_path):
    pdf = fixtures.build_figure_pdf(tmp_path)
    asset_dir = tmp_path / "assets"
    with fitz.open(str(pdf)) as doc:
        results = assets.extract_page_assets(
            doc[0], stem="figure", asset_dir=asset_dir, page_num=1
        )
    rect, md = results[0]
    # The caption "Figure 1.1 The four-quadrant model." should be the alt text.
    assert "Figure 1.1" in md


def test_extract_page_assets_empty_on_text_only_pdf(tmp_path):
    pdf = fixtures.build_text_pdf(tmp_path, pages=1)
    asset_dir = tmp_path / "assets"
    with fitz.open(str(pdf)) as doc:
        results = assets.extract_page_assets(
            doc[0], stem="text", asset_dir=asset_dir, page_num=1
        )
    assert results == []


# --- a page-sized drawing primitive is page furniture, not a figure ----------
#
# Preprints.org pages carry a black header band and a black footer band drawn
# as ONE filled path. get_drawings() reports that path's bounding box, which
# spans the whole page, so find_vector_regions returned the entire page as a
# figure: every page was rasterised and its text layer dropped (Kaufman &
# Levin, preprints202612.1538.v1, 2026-12-15: 60 of 64 pages lost their text).


def _banded_page_pdf(path, with_figure=False):
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    shape = page.new_shape()
    shape.draw_rect(fitz.Rect(0, 0, 595, 60))      # header band
    shape.draw_rect(fitz.Rect(0, 800, 595, 842))   # footer band
    shape.finish(fill=(0, 0, 0), color=None)       # one path, two subpaths
    shape.commit()
    page.insert_text((72, 200), "Body text that must survive conversion.")
    if with_figure:
        for i in range(4):
            page.draw_rect(fitz.Rect(150 + i * 40, 400, 180 + i * 40, 520),
                           color=(0, 0, 0), fill=(0.5, 0.5, 0.5))
    doc.save(str(path))
    doc.close()


def test_find_vector_regions_ignores_page_sized_band_path(tmp_path):
    pdf = tmp_path / "banded.pdf"
    _banded_page_pdf(pdf)
    doc = fitz.open(str(pdf))
    page = doc[0]
    # Precondition: the fixture really reproduces the page-sized primitive.
    assert any(assets._covers_page(d["rect"], page) for d in page.get_drawings())
    assert assets.find_vector_regions(page) == []
    assert assets.extract_page_assets(page, "banded", tmp_path / "a", 1) == []


def test_find_vector_regions_keeps_real_figure_on_banded_page(tmp_path):
    pdf = tmp_path / "banded_fig.pdf"
    _banded_page_pdf(pdf, with_figure=True)
    doc = fitz.open(str(pdf))
    regions = assets.find_vector_regions(doc[0])
    assert len(regions) == 1
    r = regions[0]
    assert 140 <= r.x0 and r.x1 <= 320 and 390 <= r.y0 and r.y1 <= 530
