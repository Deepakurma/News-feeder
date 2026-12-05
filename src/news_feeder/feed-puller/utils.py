import re
from html import unescape
from urllib.parse import urldefrag
from googlenewsdecoder import gnewsdecoder


def get_rss_image(entry):
    # 1. Check media_thumbnail (e.g., BBC)
    if entry.get("media_thumbnail"):
        return entry["media_thumbnail"][0].get("url")

    # 2. Check media_content (e.g., Indian Express, NDTV)
    if entry.get("media_content"):
        for media in entry["media_content"]:
            if media.get("url"):
                return media["url"]

    # 3. Check enclosures
    if entry.get("enclosures"):
        for enc in entry["enclosures"]:
            if enc.get("type", "").startswith("image/") and enc.get("href"):
                return enc["href"]

    # 4. Fallback: check for an <img src="..."> tag inside summary or content
    html_blob = entry.get("summary", "") or (
        entry.get("content", [{}])[0].get("value", "")
    )
    match = re.search(r'<img[^>]+src=["\']([^"\']+)["\']', html_blob)
    if match:
        return match.group(1)

    return None


HTML_TAG_RE = re.compile(r"<[^>]+>")


def clean_html(text):
    if not text:
        return None
    # Strip <a href="..."> tags and decode &nbsp; / &#039; entities
    return unescape(HTML_TAG_RE.sub(" ", text)).strip()


def resolve_link(url):
    if not url:
        return None
    # 1. Strip #publisher=newsstand or tracking fragments
    url, _ = urldefrag(url.strip())

    # 2. Decode Google News RSS wrapper links (Reuters, Groww, etc.) to real article URLs
    if "news.google.com/rss/articles/" in url:
        try:
            decoded = gnewsdecoder(url)
            if decoded.get("status"):
                return decoded["decoded_url"]
        except Exception:
            pass
    return url
