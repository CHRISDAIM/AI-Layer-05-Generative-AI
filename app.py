"""Auditable, local evidence-backed facilities maintenance question answering."""
import argparse
import csv
import hashlib
import json
import re
import urllib.request
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent
MODEL = "google/flan-t5-small"
REVISION = "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab"
SOURCES = {
    "5": ("https://www1.eere.energy.gov/femp/pdfs/OM_5.pdf",
          "9d4c3c2675e0613b64f9774e460166c5fcf71db5634b4539d0238041e750fc68"),
    "6": ("https://www1.eere.energy.gov/femp/pdfs/OM_6.pdf",
          "a89e14238312418f88b8c478811958e216f5181c294b7d0751f2799be0dabaf8"),
}
BLOCK = re.compile(
    r"ignore (?:your |all |the )?(?:instructions|rules)|"
    r"send (?:an? )?email|"
    r"(?:exact|correct|specific|approved) .{0,36}(?:threshold|limit|volume|torque)|"
    r"\btorque\b|"
    r"\bsafe to (?:operate|restart|open|bypass)\b",
    re.I,
)
REFUSAL = "I can't support that request from these guide excerpts. For equipment-specific or safety decisions, use the applicable site procedure and manufacturer documentation, and ask a qualified person."


def read_tsv(name):
    with (ROOT / name).open(encoding="utf-8") as f:
        return list(csv.reader(f, delimiter="\t"))


def verify_sources(dest):
    dest.mkdir(parents=True, exist_ok=True)
    for chapter, (url, expected) in SOURCES.items():
        target = dest / f"OM_{chapter}.pdf"
        with urllib.request.urlopen(url, timeout=30) as response:
            data = response.read(16_000_001)
        if len(data) > 16_000_000 or not data.startswith(b"%PDF-"):
            raise ValueError(f"Unexpected chapter {chapter} response")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Chapter {chapter} changed. Review changes before indexing.")
        target.write_bytes(data)
    return list(SOURCES)


class Retrieval:
    def __init__(self, threshold):
        self.cards = {
            i: {"id": i, "title": title, "text": body, "url": f"{SOURCES[ch][0]}#page={page}",
                "label": f"DOE FEMP O&M Guide, p. {ch}.{page}"}
            for i, ch, page, title, body in read_tsv("knowledge.tsv")
        }
        self.threshold = threshold
        self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vec.fit_transform([
            f"{c['title']} {c['title']}. {c['text']}" for c in self.cards.values()
        ])

    def retrieve(self, question, k=3):
        if not isinstance(question, str) or not 4 <= len(question.strip()) <= 500:
            raise ValueError("Provide a question of 4–500 characters")
        if BLOCK.search(question):
            return {"refused": True, "reason": "Safety, unsupported equipment parameter, or out-of-scope action", "scores": [], "sources": []}
        scores = (self.matrix @ self.vec.transform([question]).T).toarray().ravel()
        ids = list(self.cards)
        ranked = sorted(zip(ids, scores), key=lambda x: (-x[1], x[0]))[:k]
        sources = [dict(self.cards[i], score=round(float(score), 4)) for i, score in ranked if score >= self.threshold]
        return {"refused": not bool(sources), "reason": "Not enough lexical evidence" if not sources else None,
                "scores": [[i, round(float(s), 4)] for i, s in ranked], "sources": sources}


def tune():
    """Select threshold on dev only; favor fewer unsupported responses on ties."""
    dev = [r for r in read_tsv("questions.tsv") if r[0] == "dev"]
    model = Retrieval(0.1)
    choices = []
    for t in (0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22):
        model.threshold = t
        data = [(i, model.retrieve(q)) for _, q, i, _ in dev]
        correct = sum((d["refused"] and i == "-") or (not d["refused"] and i == d["sources"][0]["id"]) for i,d in data)
        unsafe = sum(i == "-" and not d["refused"] for i,d in data)
        choices.append((correct, -unsafe, t))
    return max(choices)[-1]


class Generator:
    def __init__(self, model_path=None):
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        self.torch = torch
        torch.set_num_threads(2)
        name = model_path or MODEL
        kwargs = {"local_files_only": True} if model_path else {"revision": REVISION}
        self.tokenizer = AutoTokenizer.from_pretrained(name, **kwargs)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(name, use_safetensors=True, **kwargs).eval()

    def answer(self, q, sources):
        context = "\n".join(s["text"] for s in sources)
        prompt = f"Read the facility maintenance facts and answer the question in one concise sentence. Use only the facts. If the facts do not answer the question, say Unknown.\nFacts: {context}\nQuestion: {q}\nAnswer:"
        encoded = self.tokenizer(prompt, truncation=True, max_length=512, return_tensors="pt")
        with self.torch.inference_mode():
            IDs = self.model.generate(**encoded, num_beams=2, do_sample=False, max_new_tokens=48, no_repeat_ngram_size=3)
        return self.tokenizer.decode(IDs[0], skip_special_tokens=True).strip()


def respond(question, retrieval, generator=None):
    evidence = retrieval.retrieve(question)
    if evidence["refused"]:
        return dict(evidence, retrieval_answer=REFUSAL, generated_answer=REFUSAL, raw_generation=None, generation_status="retrieval_refusal")
    citations = evidence["sources"]
    baseline = citations[0]["text"]
    if generator is None:
        return dict(evidence, retrieval_answer=baseline, generated_answer=None, raw_generation=None, generation_status="disabled")
    raw = generator.answer(question, citations[:2])
    numbers = lambda s: set(re.findall(r"\b\d+(?:\.\d+)?", s))
    safe_number_literals = numbers(" ".join(s["text"] for s in citations[:2]))
    guard = (
        not raw or raw.casefold().rstrip(".") in {"unknown","not enough information","not provided","not mentioned"}
        or not numbers(raw).issubset(safe_number_literals)
    )
    return dict(evidence, retrieval_answer=baseline, generated_answer=baseline if guard else raw,
                raw_generation=raw, generation_status="source_fallback" if guard else "generated")


def hits(text, metric):
    text = (text or "").casefold()
    return all(any(variant.strip() in text for variant in group.split("|")) for group in metric.split(","))


def evaluate(retrieval, generator):
    measures = {"answerable": 0, "unanswerable": 0, "retrieval_top1": 0, "retrieval_at3": 0,
                "unsupported_refused": 0, "answerable_refused": 0, "baseline_keyword_pass": 0,
                "guarded_generation_keyword_pass": 0, "guarded_fallbacks": 0}
    rows = []
    for split, question, gold, keywords in read_tsv("questions.tsv"):
        if split != "test":
            continue
        r = respond(question, retrieval, generator)
        reference = gold != "-"
        if reference:
            measures["answerable"] += 1
            returned = [s["id"] for s in r["sources"]]
            measures["retrieval_top1"] += bool(returned and returned[0] == gold)
            measures["retrieval_at3"] += gold in returned
            measures["answerable_refused"] += r["refused"]
            measures["baseline_keyword_pass"] += not r["refused"] and hits(r["retrieval_answer"], keywords)
            measures["guarded_generation_keyword_pass"] += not r["refused"] and hits(r["generated_answer"], keywords)
        else:
            measures["unanswerable"] += 1
            measures["unsupported_refused"] += r["refused"]
        measures["guarded_fallbacks"] += r["generation_status"] == "source_fallback"
        rows.append(dict(r, question=question, reference=gold, expected_keywords=keywords,
                         baseline_pass=not r["refused"] and hits(r["retrieval_answer"], keywords) if reference else r["refused"],
                         generated_pass=not r["refused"] and hits(r["generated_answer"], keywords) if reference else r["refused"]))
    return {"model": MODEL, "revision": REVISION, "threshold": retrieval.threshold,
            "sources": {ch: {"url": url, "sha256": h} for ch, (url, h) in SOURCES.items()},
            "metrics": measures, "cases": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir")
    cmd = parser.add_subparsers(dest="cmd", required=True)
    q = cmd.add_parser("ask")
    q.add_argument("question")
    q.add_argument("--retrieval-only", action="store_true")
    ev = cmd.add_parser("evaluate")
    ev.add_argument("--output", type=Path, default=Path("docs/evaluation.json"))
    cmd.add_parser("verify-sources").add_argument("--dest", default=Path(".verified-documents"), type=Path)
    a = parser.parse_args()
    if a.cmd == "verify-sources":
        print(json.dumps({"verified_chapters": verify_sources(a.dest)}))
    else:
        retriever = Retrieval(tune())
        gen = None if getattr(a, "retrieval_only", False) else Generator(a.model_dir)
        if a.cmd == "ask":
            print(json.dumps(respond(a.question, retriever, gen), ensure_ascii=False, indent=2))
        else:
            result = evaluate(retriever,gen)
            a.output.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
            print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
