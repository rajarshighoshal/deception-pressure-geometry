"""Keep the public longform article self-contained, accurate, and accessible."""

from __future__ import annotations

import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
ARTICLE = REPO_ROOT / "docs" / "index.md"
LAYOUT = REPO_ROOT / "docs" / "_layouts" / "article.html"
DESKTOP_FIGURES = {
    "representation_reconstruction_blog.png",
    "representation_structure_blog.png",
    "representation_factorization_blog.png",
}
MOBILE_FIGURES = {name.replace("_blog.png", "_mobile_blog.png") for name in DESKTOP_FIGURES}


def test_article_uses_responsive_shipped_figures_by_relative_path() -> None:
    text = ARTICLE.read_text(encoding="utf-8")
    desktop = set(re.findall(r'<img src="figures/([^"/]+\.png)"', text))
    mobile = set(re.findall(r'srcset="figures/([^"/]+\.png)"', text))

    assert desktop == DESKTOP_FIGURES
    assert mobile == MOBILE_FIGURES
    assert text.count('<figure class="evidence-figure">') == 3
    assert text.count("<figcaption") == 3
    assert "raw.githubusercontent.com" not in text
    for name in desktop | mobile:
        assert (REPO_ROOT / "docs" / "figures" / name).is_file()


def test_article_has_meaningful_figure_alt_text_and_table_captions() -> None:
    text = ARTICLE.read_text(encoding="utf-8")
    alt_texts = re.findall(r'<img[^>]+alt="([^"]+)"', text)

    assert len(alt_texts) == 3
    assert all(len(alt) >= 100 for alt in alt_texts)
    assert all("chart" not in alt.lower() for alt in alt_texts)
    assert text.count("<caption") == 3
    assert text.count('class="responsive-table"') == 3
    assert text.count('class="visual-header') >= 7
    assert text.count('class="visual-caption"') >= 6
    assert text.count('class="technical-ledger"') == 2
    assert text.count('data-label="') >= 20



def test_visual_captions_are_integrated_into_result_cards() -> None:
    text = ARTICLE.read_text(encoding="utf-8")
    css = (REPO_ROOT / "docs" / "assets" / "article.css").read_text(encoding="utf-8")

    assert text.count('caption class="sr-only"') == 3
    assert '<caption>Held-out-family' not in text
    assert '<caption>Specificity margins' not in text
    assert 'class="visual-card visual-card--boundary-table"' in text
    assert '.visual-header' in css
    assert '.visual-caption' in css
    assert '--paper: #e9e2d5' in css
    assert '--blue: #1f5e8c' in css
    assert '--amber: #b0722a' in css

def test_article_preserves_the_human_authorship_boundary() -> None:
    text = ARTICLE.read_text(encoding="utf-8")

    assert "The author wrote the post" in text
    assert "owns the research design, methodology, claims, and prose" in text
    assert "AI-written" not in text
    assert "AI-coauthored" not in text


def test_article_contains_no_private_or_editor_capability_links() -> None:
    text = ARTICLE.read_text(encoding="utf-8").lower()

    forbidden = (
        ".private/",
        "/users/",
        "/workspace/",
        "editpost?",
        "runpod_results",
        "request_sha256=",
        "run_contracts_sha256=",
    )
    assert [marker for marker in forbidden if marker in text] == []


def test_article_preserves_the_scientific_claim_boundaries() -> None:
    text = ARTICLE.read_text(encoding="utf-8")
    lower = text.lower()

    forbidden_phrases = (
        "two identical conversations",
        "where the state would move",
        "the deception-specific residue is real — it is positive on both metrics",
        "the source side is not as compressible",
    )
    assert [phrase for phrase in forbidden_phrases if phrase in lower] == []

    required = (
        "offline reconstruction only",
        "developmental bank",
        "56/60 against a required 57/60",
        "retrospective unregistered descriptive",
        "post-evidence registered descriptive",
        "privileged truth-aware explanatory baseline",
        "within the typed-graph estimator",
        "normalized-error interval crossing zero",
        "desired status",
        "destination program",
        "not a target-free",
        "has not been injected",
    )
    assert [phrase for phrase in required if phrase.lower() not in lower] == []


def test_article_has_skimmer_and_method_visuals() -> None:
    text = ARTICLE.read_text(encoding="utf-8")

    assert 'class="lead-dashboard"' in text
    assert 'class="lead-finding"' in text
    assert text.count('class="insight-tile ') == 2
    assert 'class="method-map"' in text
    assert 'class="visual-card visual-card--ranking"' in text
    assert 'class="visual-card visual-card--specificity"' in text
    assert 'class="visual-card visual-card--structure"' in text
    assert 'class="term-strip"' in text
    assert 'class="evidence-ladder"' in text
    assert "0.9326" in text
    assert "0.4839" in text


def test_article_index_targets_stable_sections() -> None:
    text = ARTICLE.read_text(encoding="utf-8")

    assert '<nav class="article-index" aria-label="On this page">' in text
    anchors = ("object", "reconstruction", "specificity", "factorization", "control", "meaning")
    for anchor in anchors:
        assert f'href="#{anchor}"' in text
        assert f'id="{anchor}"' in text


def test_article_metadata_uses_current_assets_and_dates() -> None:
    article = ARTICLE.read_text(encoding="utf-8")
    layout = LAYOUT.read_text(encoding="utf-8")

    assert 'published: "July 2026"' in article
    assert 'updated: "August 2, 2026"' in article
    assert 'og_image: "figures/addressability_social_card.png"' in article
    assert "page.published" in layout
    assert "page.updated" in layout
    assert "page.og_image" in layout
    assert "page.og_image_alt" in layout
    assert "structured_action_control_audit.png" not in layout
    assert "{{ page.byline }}" in layout


def test_pages_configuration_targets_the_project_site() -> None:
    config = (REPO_ROOT / "docs" / "_config.yml").read_text(encoding="utf-8")

    assert 'url: "https://rajarshighoshal.github.io"' in config
    assert 'baseurl: "/deception-pressure-geometry"' in config


PAGES_ROOT = "https://rajarshighoshal.github.io/deception-pressure-geometry"
STUDY_TITLE = (
    "Geometric Flow in Deception-Induced Activation: A cross-experiment audit of "
    "pressure-induced false commitment in Llama-3.1-8B-Instruct"
)


def test_layout_carries_exact_highwire_scholar_tags() -> None:
    layout = LAYOUT.read_text(encoding="utf-8")

    for tag in (
        f'<meta name="citation_title" content="{STUDY_TITLE}">',
        '<meta name="citation_author" content="Ghoshal, Rajarshi">',
        '<meta name="citation_publication_date" content="2026/12/11">',
        f'<meta name="citation_pdf_url" content="{PAGES_ROOT}/paper.pdf">',
        '<meta name="citation_doi" content="10.5281/zenodo.25104958">',
    ):
        assert layout.count(tag) == 1, tag


def test_pdf_is_linked_visibly_and_shipped_beside_the_landing_page() -> None:
    layout = LAYOUT.read_text(encoding="utf-8")
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    pdf = REPO_ROOT / "docs" / "paper.pdf"

    assert layout.count("[Download Technical Report (PDF)]") == 1
    assert "relative_url }}\">[Download Technical Report (PDF)]" in layout
    assert "[Download Technical Report (PDF)](docs/paper.pdf)" in readme
    assert pdf.is_file()
    assert pdf.read_bytes().startswith(b"%PDF-")
    assert pdf.stat().st_size < 5 * 1024 * 1024
    # Jekyll copies it verbatim only if it is not excluded from the site.
    config = (REPO_ROOT / "docs" / "_config.yml").read_text(encoding="utf-8")
    assert "paper.pdf" not in config


def test_latex_sources_are_tracked_but_build_junk_is_ignored() -> None:
    ignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()

    assert (REPO_ROOT / "paper_src" / "paper.tex").is_file()
    for pattern in ("paper_src/*.aux", "paper_src/*.log", "paper_src/*.out"):
        assert pattern in ignore
    assert "paper_src/paper.tex" not in ignore
    assert "docs/paper.pdf" not in ignore
