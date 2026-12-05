import json
import chromadb
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from model import model_filtering

BASE_DIR = Path(__file__).resolve().parent
JSON_PATH = BASE_DIR.parent / "feed_puller" / "general_news.json"
CHROMA_DIR = BASE_DIR / "chroma_news_db"

with open(
    JSON_PATH,
    "r",
    encoding="utf-8",
) as f:
    articles = json.load(f)

docs = []
seen_links = set()
skipped = 0

for article in articles:
    content = article["content"]
    link = article["link"]

    if not content or link in seen_links:
        skipped += 1
        continue

    seen_links.add(link)

    docs.append(
        Document(
            page_content=f"{article['title']}\n\n{content}",
            metadata={
                "region": article.get("region") or "",
                "source": article.get("source") or "",
                "title": article.get("title") or "",
                "summary": article.get("summary") or "",
                "image": article.get("image") or "",
                "link": article.get("link") or "",
                "published": article.get("published") or "",
            },
        )
    )

print(f"Articles:{len(articles)}")
print(f"Docs created:{len(docs)}")
print(f"Docs skipped:{skipped}")


splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
chunks = splitter.split_documents(docs)
print(f"Chunks created:{len(chunks)}")

embedor = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path=CHROMA_DIR)
client.delete_collection("daily_news")

vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embedor,
    persist_directory="./chroma_news_db",
    collection_name="daily_news",
)
print("Saved to chroma!")

# --------------------------------Fetch topic based articles from vector-store for model-----------------------------


def retrieve_relavant_topics(vector_db, topics):
    fetched_docs = {}

    for topic in topics:
        relavant_docs = vector_db.similarity_search(topic, k=10)

        for doc in relavant_docs:
            metadata = doc.metadata
            link = metadata.get("link")

            if not link:
                continue

            if link not in fetched_docs:
                fetched_docs[link] = {
                    "title": metadata.get("title"),
                    "content": doc.page_content,
                    "image": metadata.get("image"),
                    "source": metadata.get("source"),
                    "link": metadata.get("link"),
                    "published": metadata.get("published"),
                }

    return list(fetched_docs.values())


DEFAULT_TOPIC_QUERIES = [
    "AI models, LLMs, developer tools, cybersecurity, and semiconductors",
    "Indian economy, RBI policy, markets, stocks, startups, and corporate deals",
    "Real estate, infrastructure, energy, and industrial policy",
    "Major global politics, geopolitics, and international trade",
]

fetched_articles = retrieve_relavant_topics(DEFAULT_TOPIC_QUERIES)
filtered_articles = model_filtering(fetched_articles)

print(f"Results of the run: \n")

for i, item in enumerate(filtered_articles[:5], 1):
    print(f"{i}. {item['title']} ({item['source']})")
    for bullet in item["summary"]:
        print(f"   - {bullet}")
    print(f"   Link: {item['link']}\n")
