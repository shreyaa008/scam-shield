# Scam Shield

Scam Shield helps people, especially elderly people, check whether an SMS, WhatsApp message, call transcript or payment screenshot is a scam. It says **scam / unsure / safe**, explains why in simple words (English, Hinglish, Hindi or Punjabi), cites its sources, and tells the person what to do next.

> **Status: first full draft.** All the code is written, but it has **not been run or tested yet**. We will run, test and fix it stage by stage as part of the learning plan. Expect small errors on first run: finding and fixing them is part of the learning.

## What it covers

| Topic | Where |
|---|---|
| ML basics, TF-IDF, logistic regression, precision / recall | `src/scamshield/text/baseline.py`, `metrics.py` |
| Embeddings, cosine similarity | `src/scamshield/rag/embeddings.py` |
| Transformers, BERT (encoder), fine-tuning | `src/scamshield/text/bert_finetune.py` |
| RAG (chunking, vector store, retrieval, generation) | `src/scamshield/rag/` |
| LangChain / LlamaIndex rebuild (you will add this) | `src/scamshield/rag_frameworks/` (Stage 3, week 11) |
| Redis caching, semantic caching | `src/scamshield/cache/answer_cache.py` |
| CAG (cache-augmented generation) | `src/scamshield/cag/cag.py` |
| ViT / Swin image classifier | `src/scamshield/images/` |
| VAE, GAN, U-Net, diffusion | `labs/` |
| LoRA fine-tuning | `src/scamshield/lora/` |
| Evaluation | `src/scamshield/eval/` |
| API, web page, Docker | `src/scamshield/api/`, `web/`, `Dockerfile` |

## Folder map

```
scam-shield/
  data/
    seed/scam_seed.csv        100 hand-written example messages (English, Hinglish, Punjabi in Roman script)
    knowledge_base/*.md       12 short scam notes that RAG searches
    eval/rag_questions.csv    20 questions with the correct document, for measuring retrieval
    lora/explanations_seed.csv  examples for LoRA fine-tuning
    images/                   your screenshots go here (see data/images/README.md)
    raw/                      put the SMS Spam Collection here (Kaggle spam.csv OR UCI SMSSpamCollection)
  src/scamshield/
    config.py                 every setting in one place
    data.py, metrics.py       dataset loading / splitting, precision-recall helpers
    text/                     preprocessing, baseline, BERT, classifier wrapper
    rag/                      chunking, embeddings, vector store, retriever, generator
    cag/  cache/              CAG and the Redis / in-memory answer cache
    images/                   dataset, ViT/Swin training, detector, augmentation
    lora/                     LoRA training and generation
    eval/                     scripts that measure each part
    pipeline.py               the whole text flow in one class
    api/                      FastAPI app
  labs/                       VAE, GAN, tiny diffusion model (MNIST)
  web/index.html              chat page
  docs/                       ARCHITECTURE, LEARNING_PATH, decision-log
  tests/                      93 automated tests (pytest): run `python -m pytest`
```

## Quick start (the lightest version)

Needs Python 3.10 or newer. This version uses no GPU, no API key and no Redis.

```bash
cd scam-shield
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS / Linux

pip install -r requirements.txt
pip install -e .
copy .env.example .env           # Windows   (macOS / Linux: cp .env.example .env)

# Optional but recommended: adds about 5,500 public SMS messages. EITHER download spam.csv from Kaggle
# ("SMS Spam Collection Dataset") into data/raw/, OR run:  python scripts/download_uci.py
# Stored somewhere else? Set SMS_DATA_FILE=path/to/file in .env
python -m scamshield.text.baseline          # trains the baseline classifier
python -m scamshield.eval.eval_text --model baseline   # also prints the Indian holdout check
python -m pytest                            # all tests should pass

uvicorn scamshield.api.main:app --reload    # then open http://127.0.0.1:8000
```

In this light mode, explanations come from a simple template (the best-matching knowledge base note) and retrieval uses TF-IDF. Each stage in `docs/LEARNING_PATH.md` upgrades one part.

## Switching parts on

| Want | Do |
|---|---|
| Real embeddings for retrieval | `pip install -r requirements-ml.txt`, then leave `EMBEDDER=auto` |
| LLM-written explanations | put `ANTHROPIC_API_KEY` in `.env` |
| Redis cache | run Redis (`docker run -p 6379:6379 redis:7-alpine`) and set `REDIS_URL=redis://localhost:6379/0` |
| BERT classifier | `python -m scamshield.text.bert_finetune`, then `TEXT_MODEL=bert` |
| Chroma vector database | `VECTOR_STORE=chroma` |
| CAG instead of RAG | `ANSWER_MODE=cag` (needs the API key) |
| Image detector | add images to `data/images/`, then `python -m scamshield.images.train_detector` |
| Your own LoRA explainer | `python -m scamshield.lora.train_lora`, then `LLM_BACKEND=lora` |

## Things you must do yourself

- **Replace the starter knowledge base.** The 12 notes in `data/knowledge_base/` are plain starter notes written for this project. Replace them with text copied from official pages (RBI, NPCI, SEBI, cybercrime.gov.in, your bank) and put the real link on each `Source:` line. Check the helpline and website names against the official pages before you demo this to anyone.
- **Grow the Hinglish / Hindi / Punjabi data.** 100 seed messages are only enough to make the code run. Use your own examples, anonymised ones from family who agree, and public datasets. Never use real people's private messages without permission.
- **Get the Hindi and Punjabi explanations checked** by a native speaker before using them with real people.

## Safety and privacy

- Phone numbers and long numbers are masked before logging and before any text is sent to an outside LLM.
- The API never logs the raw message.
- A "safe" verdict is never a guarantee. The app always reminds people not to share OTPs or PINs.
- Keep any image generator inside your own research code. Do not publish a tool that creates fake payment screenshots.

## Known limits (good interview material)

- Embeddings capture topic better than truth: "KYC expired" and "KYC updated" look alike. The semantic cache therefore also requires the same verdict.
- The seed data is small and partly synthetic, so its scores are not meaningful until you grow it. With the seed alone the test set has only about 20 rows, and a classic KYC/OTP scam can land in "unsure".
- "unsure" is defined on validation data: it starts just above the score that 90% of known-safe messages stay under, and ends at the scam threshold.
- The in-memory semantic cache scans every stored vector. Fine for thousands of entries, not millions.
- The classifier sees one message at a time. It cannot follow a scam conversation across many messages.