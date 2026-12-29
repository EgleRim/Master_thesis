# Evaluating LLMs on Lithuanian benchmarks

This repository contains code used in the master's thesis. 15 Lithuanian benchmarks were evaluated on five open-weight models
(Lt-Llama-2, EuroLLM, Llama 3.1, Qwen3, Gemma 3) and three API models (GPT-6 Sol, GPT-6 Luna, Claude Opus 5.5)
with [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness).

## Files

| File | Contents |
|---|---|
| `lt_eval.zip` | the benchmarks: task files (YAML), data and scoring code |
| `open_models.ipynb` | runs the open models (GPU needed) |
| `API_runs.ipynb` | runs the API models through the providers' Batch APIs |
| `analyze_results.ipynb` | analysis of model scores, using significance tests, breakdowns and plots |
| `token_analysis.py` | tokenizer fertility calculation |
| `requirements.txt` | Python packages |

## How to run

1. Unzip `lt_eval.zip` and install the packages:
   ```
   pip install -r requirements.txt
   ```
2. **Open models:** run `open_models.ipynb` on a machine with a GPU (the thesis used one A100, 40 GB).
   Some models need a Hugging Face token with access to them.
3. **API models:** set `OPENAI_API_KEY` and `ANTHROPIC_API_KEY`, then run `API_runs.ipynb`.
4. **Analysis:** set the results and output folders at the top of `analyze_results.ipynb` and run it.
   It needs `dictation_scoring.py` (from `lt_eval`) in the same folder.


## Data

The benchmarks are built from Lithuanian sources (Kengūra competitions, the BLKŽ dictionary,
VLKK dictations and others). Their texts belong to the original authors and are provided for research use only.
