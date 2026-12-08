# AI Layer 05: Facilities Maintenance Field Guide

A local generative AI assistant that helps facilities teams look up concepts in the U.S. Department of Energy’s O&M guide. It compares a short FLAN-T5 response with a retrieval-only answer and always exposes the evidence notes and source pages. It does not inspect machines, determine safe operating conditions, or send messages.

**Try the demo:** download or clone the repo and open `docs/index.html`. Choose a question to compare two actual benchmark outputs. This site runs offline and does not run a model in the browser. The command-line app below generates new answers on CPU.

## Run from a clean checkout

Use Python 3.12. Optional: in your virtual environment, install a CPU PyTorch wheel from the [official installation selector](https://pytorch.org/get-started/locally/) before the remaining dependencies.

```sh
python -m venv .venv
# Activate the environment for your OS before continuing.
python -m pip install -r requirements.txt
python app.py verify-sources
python app.py ask "Which HVAC reading helps schedule filter replacement?"
python app.py ask --retrieval-only "How does predictive maintenance differ from preventive maintenance?"
python app.py evaluate
python make_demo.py
python -m unittest discover -s tests -v
```

On the first generation run, the app downloads the pinned revision of [Google FLAN-T5 Small](https://huggingface.co/google/flan-t5-small/tree/0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab) (weights about 238 MiB; model licensed Apache 2.0). For offline use, pre-download the pinned model and tokenizer files to a local directory and use `python app.py --model-dir /path/to/model ask "…"`. The exact weights evaluated had SHA-256 `495fa51e204676f1a857a9fc13c4c89f3f5ba9f480b898cebca02add25e6d749`. No API, key, or training on customer records.

## Evidence and design

- [DOE FEMP, O&M Best Practices Guide Release 3.0, chapter 5](https://www1.eere.energy.gov/femp/pdfs/OM_5.pdf) and [chapter 6](https://www1.eere.energy.gov/femp/pdfs/OM_6.pdf), 2010. `verify-sources` downloads those PDFs and fails on a SHA-256 mismatch. It does not automatically approve new content. The application indexes 17 human-readable paraphrases in `knowledge.tsv`; the original source PDFs and model weights are not redistributed.
- TF-IDF cosine scores rank notes. A small separate seven-question development set selects a score threshold (0.18); explicit rules decline unsupported site-specific parameters, safety authorizations and action requests. A lexical score is not a confidence probability.
- The baseline returns the first source note. The generative path prompts the pinned seq2seq model with at most two retrieved notes, uses deterministic beam decoding, and labels a fallback when it detects an empty response, an explicit no-answer, or a new numeric literal. Source links come from the verified note metadata, not generated text; additional retrieved notes may be shown for inspection.
- An evidence link shows source provenance, not semantic proof that the answer is correct. Start from the original document for consequential decisions; this 2010 guide is not a site manual or a substitute for a competent person.

## Results from a real local FLAN-T5 run

| Metric | Result |
|---|---:|
| Primary evidence first | 14/15 answerable |
| Primary evidence in top three returned | 15/15 answerable |
| Unsupported questions refused | 7/8 |
| Retrieval-only keyword pass | 15/15 answerable |
| Generation with fallback keyword pass | 14/15 answerable |
| Fallbacks to a source note | 5/23 questions |

These are 23 hand-authored test questions with intended evidence notes and substring-based checks, not an independent test corpus or human-rating study. The test spans 15 answerable and eight unsupported cases; it does not establish that future wording or other equipment will work. The browser exposes every test row and `docs/evaluation.json` includes raw generated text for inspection. A run produced the unhelpful fragment “a).” for a compressed-air question, and a payroll request retrieved an unrelated maintenance note. Those are real failure modes: lexical retrieval can accept an irrelevant query, and the model is not reliably more useful than returning a vetted note. **Use retrieval-only by default for workplace triage** until broader human review and better scope detection justify generative answers. No automation or external actions are supported.

## Reproducibility and deployment

`app.py` handles input validation, source hash checks, retrieval, generation, refusal and repeatable evaluation. `make_demo.py` embeds the results in one offline HTML file; serve `docs/` as a static site, or open the file directly. `.github/workflows/verify.yml` tests retrieval/guardrails and that the demo is reproducibly generated, without downloading model weights. Re-run the full CLI benchmark on a separate CPU runner before changing the model or threshold. This is a portfolio prototype, not a calibrated or operationally approved system.
