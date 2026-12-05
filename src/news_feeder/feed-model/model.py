import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

BASE_MODEL = "Qwen/Qwen3-8B"
ADAPTER_PATH = "deepakurma/news-feeder-101"

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token = tokenizer.eos_token
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=quant_config,
    torch_dtype=torch.float16,
    device_map="auto",
)

model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)


def parse_model_reply(reply):
    if not reply.startswith("KEEP"):
        return None

    title = ""
    bullets = []

    for line in reply.splitlines():
        if line.startswith("Title:"):
            title = line.replace("Title:", "").strip()
        elif line.startswith("- "):
            bullets.append(line[2:].strip())

    return {"title": title, "summary": bullets}


def model_filtering(articles):
    final_articles = []
    covered_headlines = []

    for article in articles:
        content = article["content"]

        PROMPT_TEMPLATE = """You are the editorial filter and summarizer for a personalized news digest. Read the article carefully and decide whether to KEEP or SKIP it.
        KEEP high-signal stories in: AI/LLMs, software engineering & developer tools, cybersecurity & cryptography, semiconductors & compute infrastructure, business/startups/markets/stocks/gold/commodities, macroeconomics, or consequential public policy & major infrastructure.
        SKIP local crime or accidents, wildlife/paleontology/entertainment fluff, partisan mudslinging or routine protests without substantive policy change, single-stock brokerage tips or daily price tickers without broader market/policy impact, thin/truncated items, and stories already covered in Previously covered headlines.
        Scale summary detail to article length and substance: write 2 bullets for concise items, 3 bullets for standard multi-fact stories, and up to 4 bullets for rich, detailed reports—strictly grounded in the article without guessing or copying author bios/tags/promos.
        If KEEP, output:
        KEEP
        Title: [clear factual headline]
        Summary:
        - [bullet 1]
        - [bullet 2]
        [optional - bullet 3 / bullet 4]
        If SKIP, output strictly: SKIP

        Previously covered headlines: {previously_covered}

        Article: {content}"""

        prompt = PROMPT_TEMPLATE.format(
            previously_covered="; ".join(covered_headlines)
            if covered_headlines
            else "None",
            content=content,
        )

        messages = [{"role": "user", "content": prompt}]
        input_prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, enable_thinking=False, add_generation_prompt=True
        )

        inputs = tokenizer(input_prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=800)
        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = output_ids[0, prompt_len:]

        model_reply = tokenizer.decode(generated_ids, skip_special_tokens=True)

        parsed_reply = parse_model_reply(model_reply)

        if parsed_reply:
            covered_headlines.append(parsed_reply["title"])
            final_articles.append(
                {
                    **parsed_reply,
                    "link": article["link"],
                    "image": article["image"],
                    "source": article["source"],
                    "published": article["published"],
                }
            )

    return final_articles
