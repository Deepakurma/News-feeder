import json
import feedparser
import trafilatura
from datetime import date
from email.utils import parsedate_to_datetime
from utils import get_rss_image, clean_html, resolve_link
from concurrent.futures import ThreadPoolExecutor
from feed_sources import FEEDS_BY_CATEGORY


TODAY = date.today()


def is_today(entry):
    pub_str = entry.get("published") or entry.get("updated")
    if not pub_str:
        return False
    try:
        return parsedate_to_datetime(pub_str).date() == TODAY
    except (ValueError, TypeError):
        return pub_str[:10] == TODAY.isoformat()


# feed_sources = FEEDS_BY_CATEGORY["general"]["finance"]["tech"]["science"]
categories = ["general", "finance", "tech", "science"]
feed_sources = [feed for cat in categories for feed in FEEDS_BY_CATEGORY[cat]]

feed_output = []


def get_full_article(entry):
    raw_link = entry.get("link")
    link = resolve_link(raw_link)
    downloaded = trafilatura.fetch_url(link) if link else None
    clean_doc = (
        trafilatura.bare_extraction(downloaded, with_metadata=True)
        if downloaded
        else None
    )

    clean_summary = clean_html(entry.get("summary"))

    return {
        "region": source["region"],
        "source": source["name"],
        "title": entry.get("title"),
        "summary": clean_summary,
        "content": clean_doc.text if clean_doc else None,
        "image": (clean_doc.image if clean_doc else None) or get_rss_image(entry),
        "link": entry.get("link"),
        "published": entry.get("published"),
    }


for source in feed_sources:
    feed = feedparser.parse(source["url"])

    todays_entries = [entry for entry in feed.entries if is_today(entry)]

    with ThreadPoolExecutor(max_workers=10) as pool:
        articles = list(pool.map(get_full_article, todays_entries))

    feed_output.extend(articles)

with open("general_news.json", "w", encoding="utf-8") as f:
    json.dump(feed_output, f, ensure_ascii=False)
