from feed_rag import retrieve_relavant_topics
from model import model_filtering


DEFAULT_TOPIC_QUERIES = [
    "AI models, LLMs, developer tools, cybersecurity, and semiconductors",
    "Indian economy, RBI policy, markets, stocks, startups, and corporate deals",
    "Real estate, infrastructure, energy, and industrial policy",
    "Major global politics, geopolitics, and international trade",
]

fetched_articles = retrieve_relavant_topics(DEFAULT_TOPIC_QUERIES)
filtered_articles = model_filtering(fetched_articles)
