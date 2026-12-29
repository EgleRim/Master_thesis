"""Plot how many tokens each model family needs per Lithuanian word (tokenizer fertility).

    Usage: python token_analysis.py

Lower is more efficient. Open tokenizers are counted exactly. API tokenizers are not public, so
their fertility is estimated from the input tokens reported for the literature test.
"""


import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from transformers import AutoTokenizer

PASSAGES = Path("/data/lt_literature.jsonl") #path to benchmark folder
API_RUNS = Path("/api_runs")  # folder made by lt_api_batch.py
PLOT = Path("/analysis/plots/tokenizer_fertility.png")#where to save the plot


OPEN_MODELS = {
    "Lt-Llama-2": "neurotechnology/Lt-Llama-2-7b-hf",
    "EuroLLM": "utter-project/EuroLLM-9B-2512",
    "Llama 3.1": "meta-llama/Llama-3.1-8B",
    "Qwen3": "Qwen/Qwen3-8B-Base",
    "Gemma 3": "google/gemma-3-12b-pt",
}

API_MODELS = {"GPT-6": "gpt-6-sol", 
              "Opus 5.5": "claude-opus-5-5"}



fertility = {}

# Open models: tokens/words in all literature passages
lines = PASSAGES.read_text(encoding="utf-8").strip().split("\n")
passages = [json.loads(line)["passage"] for line in lines]
n_words = len(re.findall(r"\w+", "\n".join(passages)))
for family, model in OPEN_MODELS.items():
    token_ids = AutoTokenizer.from_pretrained(model)(passages, add_special_tokens=False)["input_ids"]
    fertility[family] = sum(len(ids) for ids in token_ids) / n_words





# API models: how many input tokens does each extra word in the prompt add
for family, folder in API_MODELS.items():
    words, tokens = {}, {}  # number of words / tokens in the prompt
    for path in sorted((API_RUNS / folder).rglob("*.jsonl")):

        for line in path.read_text(encoding="utf-8").split("\n"):
            question = re.search(r'"(lt_literature[-_:#]\d+)"', line)

            # OpenAI, Anthropic and the collected answers use different names for the same number
            n_tokens = re.search(r'"(?:prompt_tokens|input_tokens|in)": ?(\d+)', line)
            if question and n_tokens:
                tokens[question[1]] = int(n_tokens[1])
            elif question and '"messages"' in line:
                request = json.loads(line)
                message = (request.get("body") or request["params"])["messages"][-1]
                words[question[1]] = len(re.findall(r"\w+", str(message["content"])))
    shared = words.keys() & tokens.keys()

    if not shared:
        raise SystemExit(f"No literature prompts with token counts found in {API_RUNS / folder}")
    
    # The slope leaves out the instruction and formatting tokens
    slope, _ = np.polyfit([words[q] for q in shared], [tokens[q] for q in shared], 1)
    fertility[f"{family} (est.)"] = slope

# Plotting
fertility = dict(sorted(fertility.items(), key=lambda item: item[1]))

fig, ax = plt.subplots(figsize=(9, 4.8))
bars = ax.bar(fertility.keys(), fertility.values())
ax.bar_label(bars, fmt="%.2f")
ax.set_title("Tokenizer fertility on Lithuanian text")
ax.set_ylabel("Tokens per word")
fig.savefig(PLOT, dpi=200, bbox_inches="tight")