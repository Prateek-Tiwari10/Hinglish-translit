# Hinglish-translit

Hinglish to Devanagari with a 61M-parameter model I trained from scratch.

**Live demo: https://hinglish-translit.gentleground-e8984580.uaenorth.azurecontainerapps.io**

API docs are at [/docs](https://hinglish-translit.gentleground-e8984580.uaenorth.azurecontainerapps.io/docs) and the weights are on [Hugging Face](https://huggingface.co/Prateek-Tiwari10/hinglish-to-devanagari-61m). The demo scales to zero when nobody is using it, so the first request after a quiet spell takes about 10 seconds.

You type Hindi the way people text it, in English letters, and get Devanagari back:

```
kya haal hai                                  →  क्या हाल है
wo pita hai, isliye uska liver kharab hai     →  वह पीता है, इसलिए उसका लिवर खराब है।
```

Nothing here is borrowed. I built the data pipeline (10B raw tokens cleaned down to 1.94B), the tokenizer, a LLaMA-style decoder and its pretraining on Hindi, and the fine-tune that turns it into a transliterator. No pretrained model or tokenizer is used anywhere. It runs on half a CPU core behind a FastAPI service on Azure Container Apps.

## Why not a lookup table?

A lookup table was my first baseline, and it's not a bad one. For each Roman word it takes the Devanagari spelling that word most often maps to in the 600k training pairs. On ordinary text that gets you a long way.

Where it can't win is words whose Roman spelling throws away the difference between two Hindi words. `pita` is पिता (father) or पीता (drinks). `kam` is कम (less) or काम (work). `kaha` is कहा (said) or कहाँ (where). A table holds one answer per spelling, so for one of the two meanings it is wrong every single time:

| you type | word lookup | this model |
| --- | --- | --- |
| mera bhai ab **pita** ban gaya hai, uska beta hua hai | मेरा भाई अब **पिता** बन गया है … ✓ | मेरा भाई अब **पिता** बन गया है … ✓ |
| mera bhai subah sirf chai **pita** hai | मेरा भाई सुबह सिर्फ़ चाय **पिता** है ✗ | मेरा भाई सुबह सिर्फ़ चाय **पीता** है। ✓ |

The model reads the whole sentence. The hard case is when the clue comes after the word: in "wo pita hai, isliye uska liver kharab hai" you only know it's about drinking once you reach the liver.

## Results

Every number below is on test data the model never trained on, scored once. v1 is the first fine-tune ([Step 6](results/d7_hinglish/step6_RESULTS.md)). v2 is the current release, after the same-spelling fix described further down ([stage7f.json](results/d7_hinglish/stage7f.json)).

| test set | n | lookup | v1 | v2 |
| --- | --- | --- | --- | --- |
| Dakshina test (sentences romanized by people), CER | 5,000 | 0.213 | 0.058 | **0.056** |
| Dakshina, only sentences not in my pretraining data, CER | 1,247 | 0.220 | 0.062 | **0.059** |
| real chat messages, CER | 180 | 0.126 | 0.040 | **0.037** |
| same-spelling words, right word (18 words, hand-written) | 258 sentences | 0.50 | 0.66 | **0.92** |
| the same, when the clue comes after the word | | 0.50 | 0.61 | **0.90** |

CER is the share of characters that are wrong, after normalizing (NFC, nukta ignored, one final `।` ignored). The lookup's 0.50 on same-spelling words is built in: averaged over both meanings, it gets one fully right and the other fully wrong.

The fix didn't cost anything elsewhere. On Dakshina, the 95% bootstrap interval for v2's CER minus v1's is [−0.0037, −0.0012], so v2 is slightly better. On the 180 chat messages the interval is [−0.0105, +0.0021], too wide to call either way.

Step 6 also found 649 Roman words with two common spellings automatically (`ki` as कि/की, `main` as मैं/में, `or` as ओर/और). Across their 10,436 occurrences in Dakshina, the right word comes out 85.0% of the time with v2, 84.3% with v1 and 78.5% with the lookup.

About 75% of Dakshina test also shows up somewhere in the web data I pretrained on. The clean part scores almost the same as the whole set, so memorization doesn't explain the results.

## The same-spelling fix (Stage 7f)

After the first release I tried to break it with sentences like the ones above. v1 got only 66% of these words right, and 61% when the clue came after the word. Mostly it had learned the more common spelling and stuck with it. So I trained a targeted fix:

1. I picked 18 Roman spellings that each cover two common Hindi words: pita, kam, hal, kaha, chita, pila, jati, har, man, dal, mil, kala, rakh, suna, chor, dar, jal, chuna.
2. I wrote 258 test sentences by hand, with the clue before the word in some and after it in others, and kept them out of training with an exact and near-duplicate check.
3. I pulled real sentences containing each word from my own cleaned corpus and romanized them so both meanings share one spelling. Each meaning is capped at 6,000 sentences so the common one doesn't drown the rare one. That gave 189,087 pairs.
4. I continued training from v1 on those, mixed with 200,000 of the original pairs so it wouldn't forget everything else.
5. I tried three learning rates and picked 1e-4 by accuracy on a dev set of these words. The rule allowed dev CER to get up to 3% worse; it got better instead, 0.084 to 0.074.
6. Release was gated: test CER couldn't rise, same-spelling accuracy had to improve, and `main`/`ki` couldn't get worse. All four checks passed.

It isn't solved. "wo pita hai, uske do bachche hain" (he's a father, he has two kids) still comes out as पीता. The fix overshot on that sentence frame. The weakest words are `dar` (डर fear / दर rate) at 0.75 and `suna` (सुना heard / सूना empty) at 0.77. Of the 24 sentence pairs I wrote for the demo page, 4 fail. The page shows the other 20 and says so.

## Try it

```bash
curl -s -X POST https://hinglish-translit.gentleground-e8984580.uaenorth.azurecontainerapps.io/api/transliterate \
  -H 'Content-Type: application/json' \
  -d '{"text": "kya haal hai"}'
# {"output":"क्या हाल है","latency_ms":123.3}
```

`GET /health` tells you which model revision and which git commit are running. Input is capped at 500 characters. Longer text is split at sentence ends, then at word boundaries, and each piece is done separately. The public URL allows 30 requests per minute per IP.

## How it's served

```
 browser / curl
      │  HTTPS
      ▼
 Azure Container Apps ingress (Consumption plan, 0–2 replicas, HTTP scale rule)
      │
      ▼
 container: uvicorn (1 worker) ──▶ FastAPI  (serve/app.py)
      │                              ├─ GET  /                    the demo page (serve/static/index.html)
      │                              ├─ POST /api/transliterate   {text} → {output, latency_ms}
      │                              ├─ GET  /api/examples        test sentences + the same-spelling pairs
      │                              ├─ GET  /health, /docs
      │                              └─ per-IP rate limit, JSON logs with latency_ms
      ▼
 model: 61M decoder on CPU (0.5 vCPU, 1 thread), greedy + KV cache, output limited to Devanagari
        weights baked into the image at build time from a pinned HF revision (serve/MODEL_ID)

 git push (serve/, model/, finetune/translit.py) ──▶ GitHub Actions:
        pytest ▶ docker build ▶ ghcr.io/…/hinglish-translit:<sha> ▶ az containerapp update (OIDC) ▶ live smoke test
```

The server and the evaluation use the same inference code, [finetune/translit.py](finetune/translit.py), so the demo behaves the way it was scored. The serving tests check that the live server reproduces the release's recorded CPU outputs exactly. Setup and deploy steps are in [DEPLOY.md](DEPLOY.md).

### Speed

Before deploying, I ran the same image locally with Azure's limits (`docker run --cpus 0.5 --memory 1g`, 1 torch thread):

| | result |
| --- | --- |
| image | 744 MB compressed (2.33 GB unpacked), CPU-only torch, weights inside |
| cold start, container start to first `/health` 200 | **7.1 s** |
| memory | about 550 MiB of 1 GiB |
| chat-length sentence (3–8 words) | p50 **302 ms**, p95 508 ms |
| Dakshina-length sentence (4–17 words) | p50 810 ms, p95 1,418 ms |

That's about 25 generated tokens a second on one core, or roughly 1.3 s per 100 characters of input.

I also load-tested the live URL on 2026-11-26 with [`hey`](https://github.com/rakyll/hey), from a laptop in India to Azure UAE North. One replica was pinned at 0.5 vCPU / 1 GiB, and the times include the network round trip. All 450 requests came back 200.

| input | concurrency | requests | p50 | p95 | requests/s |
| --- | --- | --- | --- | --- | --- |
| chat sentence, 30 chars (`main kal office nahi aa paunga`) | 1 | 100 | **301 ms** | 658 ms | **2.3** |
| chat sentence, 30 chars | 4 | 200 | 1.88 s | 2.22 s | 2.2 |
| Dakshina sentence, 95 chars | 1 | 50 | 1.11 s | 1.91 s | 0.8 |
| Dakshina sentence, 95 chars | 4 | 100 | 4.94 s | 5.24 s | 0.8 |

One replica runs one inference at a time, so throughput tops out around 2.2 chat sentences a second and extra concurrency just queues. The scale rule adds a second replica past 4 requests in flight. From zero replicas, Azure took 10.1 s to answer the first `/health`. Setting min replicas to 1 avoids that, at the cost of paying for an idle replica.

### Examples from Step 6

From the clean part of Dakshina test, picked by a fixed rule before I looked at the outputs. All 15 are in the [report](results/d7_hinglish/step6_RESULTS.md#examples).

| kind | Hinglish | model | lookup baseline |
| --- | --- | --- | --- |
| best | Jayshakti ke baad Vijayshakti gaddi par baitha. | जयशक्ति के बाद विजयशक्ति गद्दी पर बैठा। | jayshakti के बाद vijayshakti गद्दी पर बैठा। |
| best | vidyalay ke baare mein samanya jaankari is prakar hai:- | विद्यालय के बारे में सामान्य जानकारी इस प्रकार है:- | विद्यालय के baare में सामान्य jaankari इस प्रकार है:- |
| ambiguous | logon ke ye daastaa ka samay rahaa ho lekin daliton ke liye kai maayanon mein svarnakaal tha. | लोगों के ये दासता का समय रहा हो लेकिन दलितों के लिए कई मायनों में स्वर्णकाल था। | लोगों के यह daastaa का समय rahaa हो … |
| ambiguous | Kannojiya shabd men kisi jati vishesh ka aagrah nahin … | कन्नोजिया शब्द में किसी जाति विशेष का आग्रह नहीं … | kannojiya शब्द में किसी जाती विशेष … |
| worst | eka dala ke ka'i phula - vyathita hrdaya | एका दला के का'ई फुला - व्यथिता हरदया (ref: एक डाल के कई फूल - व्यथित हृदय) | एका डाला के कई फुला - vyathita hrdaya |
| worst | mem campa para akramana kara vijaya para adhikara kara liya. | मेम कैंपा पारा आक्रमणा करा विजया पारा अधिकारा करा लिया। (ref: में चंपा पर आक्रमण कर …) | मेम campa पारा akramana … |

The worst ones are scholarly romanizations that spell out the inherent *a* (`kara`, `para`). Nobody types like that in a chat, and the model never saw it.

## What it can't do

It's a transliterator now, not a Hindi language model. Fine-tuning wiped out the plain-Hindi ability: loss on Hindi text went from 2.79 to 8.75. I accepted that for this release. Mixing plain-Hindi batches back in during fine-tuning should fix it, and that's still on the list.

It expects chat-style Hinglish (`kya`, `hai`, `nahi`). Scholarly romanization with a written inherent *a* or diacritics comes out badly, as the examples above show.

Some same-spelling cases still go wrong. The `wo pita hai, …` frame leans towards पीता, and `dar` and `suna` are right only about three times in four.

Inputs over 160 characters are split into chunks that are transliterated independently, so context doesn't carry across a chunk boundary.

Where two spellings are both correct (हिंदी/हिन्दी, किए/किये), the model writes the modern one, and strict scoring counts the other as an error.

## How it was built

| step | what | result |
| --- | --- | --- |
| Data v2 (D1–D3) | all 100 Sangraha Verified Hindi files, Hindi Wikipedia and my own news crawl (~10B raw tokens). Cleaning: NFC normalization, line-level boilerplate removal, heuristic + Gopher/FineWeb-style document filters, exact + MinHash near-dedup (Jaccard ≥ 0.8), document-level split. I tried a fastText quality ranker and dropped it because it learned source style, not quality. | **1.937B** train tokens (Sangraha 86%, news 7%, Wikipedia 6% ×2) |
| Tokenizer (D4) | SentencePiece Unigram, picked from an 8-candidate grid by an intrinsic rule (fertility knee + morphology) | `hi_unigram_10240`, 9.31 bytes/token |
| Model (D5) | LLaMA-style decoder: d_model 640, 12 layers, GQA 10/5 heads, SwiGLU, RoPE, RMSNorm, tied embeddings, context 1024 | 61,128,320 params |
| Pretraining (D6) | one epoch on 2×T4 (DDP, fp16, `torch.compile`), peak LR 1e-3 from a sweep, bit-exact resume tested | test loss 2.816, perplexity 16.7 |
| Tokenizer extension (D8) | character-level Latin tokens + `<rom>`/`<dev>` added after the base vocab; the output mask allows Devanagari only | vocab 10,304 |
| Pair data (D10) | 600k synthetic Hinglish pairs: my v2 sentences romanized with chat shortcuts and spellings people actually use (Dakshina, Aksharantar); evaluation on human data only | word agreement with humans 0.643 |
| Fine-tune (D11) | full fine-tune, LR 6e-4 from a bracket, 2 epochs, picked by clean dev CER rather than loss | dev CER **0.084** |
| Evaluation (D12) | Step 6, run once: Dakshina + 180 real chat sentences, word-lookup baseline, ambiguous-word slices | v1 numbers above |
| Same-spelling fix (D7 Stage 7f) | 189k targeted pairs for 18 words + 200k replay, continued from v1, LR from 3 candidates, gated release | 0.66 → **0.92** on same-spelling words; test CER 0.058 → 0.056 |
| Serving (D13) | FastAPI + Docker → GHCR → Azure Container Apps (UAE North, 0.5 vCPU, scale to zero) via GitHub Actions | live URL above; p50 301 ms, 2.3 requests/s per replica |

Stage reports are in [results/](results/): data and tokenizer v1 (`stage*_RESULTS.md`), tokenizer v2 ([results/tokenizer_v2/](results/tokenizer_v2/)), pretraining ([results/d5d6/](results/d5d6/)) and fine-tuning ([results/d7_hinglish/](results/d7_hinglish/)). Data sources and licences are in [data/SOURCES.md](data/SOURCES.md).

## Repo layout

| path | contents |
| --- | --- |
| [data/](data/) | normalization, filters, dedup, splits, tokenization, Hinglish pair generation, the same-spelling test set |
| [tokenizer/](tokenizer/) | tokenizer sweep and the Hinglish extension |
| [model/](model/) | the decoder, KV cache, vocab surgery |
| [train/](train/) | pretraining loop (DDP, resume) |
| [finetune/](finetune/) | SFT harness, Stage 7e and 7f pipelines, shared inference (`translit.py`), Step 6 (`step6.py`) |
| [eval/](eval/) | evaluation scripts; Step 6 scoring (`translit_eval.py`) |
| [serve/](serve/) | FastAPI app, demo page, Dockerfile, tests |
| [kaggle/](kaggle/) | kernel metadata and the push script |
| [.github/workflows/](.github/workflows/) | deploy and load-test workflows |

## Reproduce

All training and evaluation ran as Kaggle kernels (CPU, 2×T4, TPU VM), never on my laptop. Every stage can resume from markers it leaves on the HF Hub.

```bash
# laptop: a thin env for pushing kernels and reading the Hub
python -m venv .venv && .venv/bin/pip install kaggle huggingface_hub

# push a stage: the code goes into the kernel, then press "Save Version" in the Kaggle editor
# with the HF_TOKEN secret ticked (versions pushed through the API can't read secrets)
EMBED_CODE=1 kaggle/push.sh "python -m finetune.step6" kaggle/d7_step6
```

To run the demo locally:

```bash
docker build -f serve/Dockerfile -t hinglish-translit .
docker run --rm -p 8000:8000 --cpus 0.5 --memory 1g hinglish-translit   # then open http://localhost:8000
```

Thresholds and seeds are in [configs/](configs/). The test suite (`pytest`) runs inside every kernel before its stage starts, and `serve/tests` runs in CI against the real released model.
