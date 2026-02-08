import argparse
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlparse, quote

import requests
import yaml
from bs4 import BeautifulSoup
from tqdm import tqdm

# --- Config ---
BASE = "https://vampirediaries.fandom.com"
API = f"{BASE}/api.php"
USER_AGENT = "TVDU-LoreQa/0.1 (personal project; contact: none)"

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

META_PATH = RAW_DIR / "metadata.jsonl"
SEED_PATH = Path("data/seed_urls.txt")
SOURCES_YAML = Path("data/sources.yaml")

SLEEP_SECONDS = 1.0  # polite throttling

# Valid canon values
VALID_CANONS = ["TVD", "TO", "LEG"]


@dataclass
class Page:
    title: str
    url: str
    fetched_at: str
    text: str
    canon: str = "TVD"
    category: str = ""


def slugify(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return re.sub(r"_+", "_", s).strip("_")


def title_from_url(url: str) -> str:
    """
    Convert a /wiki/Page_Title URL into a MediaWiki page title string.
    Example: https://.../wiki/Katerina_Petrova -> "Katerina_Petrova"
    """
    path = urlparse(url).path
    if not path.startswith("/wiki/"):
        raise ValueError(f"URL does not look like a wiki page: {url}")
    return unquote(path[len("/wiki/") :])


def fetch_via_api(page_title: str) -> str:
    """
    Fetch rendered HTML for the page content using MediaWiki parse API.
    (This avoids scraping full page HTML with nav/ads.)
    """
    params = {
        "action": "parse",
        "page": page_title,
        "prop": "text",
        "format": "json",
        "redirects": 1,  # follow MediaWiki redirects if present
    }
    r = requests.get(API, params=params, timeout=30, headers={"User-Agent": USER_AGENT})
    r.raise_for_status()
    data = r.json()

    if "error" in data:
        raise RuntimeError(f"API error for {page_title}: {data['error']}")
    return data["parse"]["text"]["*"]


def extract_clean_text(html: str) -> str:
    """
    Convert rendered HTML into readable text, stripping common wiki junk.
    This is best-effort; we can refine selectors after you inspect outputs.
    """
    soup = BeautifulSoup(html, "lxml")

    # Remove common non-content elements
    for selector in [
        "aside",
        "nav",
        ".toc",
        ".reference",
        ".references",
        ".mw-references-wrap",
        "sup.reference",
        ".portable-infobox",
        ".pi-item",
        ".navbox",
        ".metadata",
        ".mw-editsection",
        "style",
        "script",
    ]:
        for tag in soup.select(selector):
            tag.decompose()

    text = soup.get_text("\n")

    # Clean up whitespace
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    return "\n".join(lines)


def load_seed_urls(path: Path) -> list[str]:
    """
    Load URLs from a seed file. Supports:
    - blank lines
    - comments starting with '#'
    """
    urls = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        urls.append(line)
    return urls


def load_already_fetched() -> set[str]:
    """
    Read metadata.jsonl and return a set of URLs we've already fetched.
    This prevents duplicate downloads and duplicate metadata lines on rerun.
    """
    if not META_PATH.exists():
        return set()

    seen = set()
    for line in META_PATH.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
            url = rec.get("url")
            if url:
                seen.add(url)
        except Exception:
            continue
    return seen


def write_page(page: Page) -> Path:
    filename = f"fandom__{slugify(page.title)}.txt"
    out_path = RAW_DIR / filename
    out_path.write_text(page.text, encoding="utf-8")
    return out_path


def append_metadata(page: Page, out_path: Path) -> None:
    rec = {
        "title": page.title,
        "url": page.url,
        "fetched_at": page.fetched_at,
        "path": str(out_path),
        "source": "vampirediaries.fandom.com",
        "canon": page.canon,
        "category": page.category,
    }
    with META_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_sources_yaml(path: Path) -> dict:
    """Load the structured sources.yaml file."""
    if not path.exists():
        raise FileNotFoundError(f"Sources file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_urls_from_sources(sources: dict, canon_filter: str | None = None) -> list[tuple[str, str, str]]:
    """
    Extract (url, canon, category) tuples from sources.yaml structure.
    
    Args:
        sources: Parsed YAML dict
        canon_filter: If specified, only return URLs for this canon (TVD, TO, LEG)
    
    Returns:
        List of (url, canon, category) tuples
    """
    results = []
    
    for canon_key, canon_data in sources.items():
        if canon_key not in VALID_CANONS:
            continue
        if canon_filter and canon_key != canon_filter:
            continue
            
        wiki_base = canon_data.get("wiki_base", BASE + "/wiki")
        
        for category, pages in canon_data.items():
            if category in ("wiki_base",) or not isinstance(pages, list):
                continue
                
            for page_title in pages:
                # Handle URL-encoded characters
                encoded_title = quote(page_title, safe="")
                url = f"{wiki_base}/{encoded_title}"
                results.append((url, canon_key, category))
    
    return results


def ingest_from_yaml(canon_filter: str | None = None) -> None:
    """Ingest pages from sources.yaml structure."""
    if not SOURCES_YAML.exists():
        raise FileNotFoundError(f"Missing {SOURCES_YAML}. Create it first.")
    
    sources = load_sources_yaml(SOURCES_YAML)
    url_data = get_urls_from_sources(sources, canon_filter)
    already = load_already_fetched()
    fetched_at = datetime.now(timezone.utc).isoformat()
    
    new_count = 0
    skip_count = 0
    
    desc = f"Fetching {canon_filter or 'all'} pages"
    for url, canon, category in tqdm(url_data, desc=desc):
        if url in already:
            skip_count += 1
            continue
        
        try:
            title = title_from_url(url)
            html = fetch_via_api(title)
            text = extract_clean_text(html)
            
            page = Page(
                title=title, 
                url=url, 
                fetched_at=fetched_at, 
                text=text,
                canon=canon,
                category=category,
            )
            out_path = write_page(page)
            append_metadata(page, out_path)
            new_count += 1
            
            time.sleep(SLEEP_SECONDS)
            
        except Exception as e:
            print(f"\n[WARN] Failed for {url}: {e}\n")
            continue
    
    print(f"\n✅ Done. Fetched {new_count} new pages, skipped {skip_count} already-fetched.")


def main_legacy() -> None:
    """Legacy mode: ingest from seed_urls.txt (for backwards compatibility)."""
    if not SEED_PATH.exists():
        raise FileNotFoundError("Missing data/seed_urls.txt (create it with one URL per line).")

    urls = load_seed_urls(SEED_PATH)
    already = load_already_fetched()
    fetched_at = datetime.now(timezone.utc).isoformat()

    for url in tqdm(urls, desc="Fetching pages"):
        if url in already:
            continue

        try:
            title = title_from_url(url)
            html = fetch_via_api(title)
            text = extract_clean_text(html)

            page = Page(title=title, url=url, fetched_at=fetched_at, text=text)
            out_path = write_page(page)
            append_metadata(page, out_path)

            time.sleep(SLEEP_SECONDS)

        except Exception as e:
            print(f"\n[WARN] Failed for {url}: {e}\n")
            continue


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest TVD Universe wiki pages into the corpus."
    )
    parser.add_argument(
        "--canon",
        choices=VALID_CANONS,
        default=None,
        help="Ingest only pages for a specific canon (TVD, TO, LEG).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        dest="ingest_all",
        help="Ingest all pages from all canons in sources.yaml.",
    )
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="Use legacy seed_urls.txt mode instead of sources.yaml.",
    )
    args = parser.parse_args()
    
    if args.legacy:
        print("Using legacy seed_urls.txt mode...")
        main_legacy()
    elif args.ingest_all:
        print("Ingesting all canons from sources.yaml...")
        ingest_from_yaml(canon_filter=None)
    elif args.canon:
        print(f"Ingesting {args.canon} pages from sources.yaml...")
        ingest_from_yaml(canon_filter=args.canon)
    else:
        # Default: show help
        parser.print_help()
        print("\nExamples:")
        print("  python src/ingest_fandom.py --canon TVD    # Ingest TVD pages only")
        print("  python src/ingest_fandom.py --canon TO     # Ingest The Originals pages")
        print("  python src/ingest_fandom.py --canon LEG    # Ingest Legacies pages")
        print("  python src/ingest_fandom.py --all          # Ingest all canons")
        print("  python src/ingest_fandom.py --legacy       # Use old seed_urls.txt")


if __name__ == "__main__":
    main()
