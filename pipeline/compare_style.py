"""Проверка на чужом стиле речи: финалисты на ручных фразах dev_v1. python -m pipeline.compare_style"""
import pandas as pd

from app.model import clean
from pipeline.features import build_pipeline
from pipeline.steps import ROOT, load_params

FINALISTS = {
    "words": {"words": "none", "C": 3.0},
    "words+bi+char": {"words": "none", "word_ngrams": 2, "char_ngrams": True, "C": 10.0},
    "stem+bi+char": {"words": "stem_no_stop", "word_ngrams": 2, "char_ngrams": True, "C": 10.0},
    "minilm": {"words": "off", "minilm": True, "C": 10.0},
    "words+bi+char+minilm C=1": {"words": "none", "word_ngrams": 2, "char_ngrams": True, "minilm": True, "C": 1.0},
    "words+bi+char+minilm C=10": {"words": "none", "word_ngrams": 2, "char_ngrams": True, "minilm": True, "C": 10.0},
}


def main() -> None:
    train = pd.read_csv(ROOT / "data/processed/train.csv")
    hand = pd.read_csv(ROOT / "eval/dev_v1.csv")
    seed, rows = load_params()["data"]["seed"], []
    for name, cfg in FINALISTS.items():
        pipe = build_pipeline(cfg, seed).fit(train["text"], train["team"])
        hand[name] = pipe.predict(hand["text"].map(clean))
        ok = hand[name] == hand["expected"]
        rows.append({"features": name, "correct": int(ok.sum()), "total": len(ok), "accuracy": round(ok.mean(), 3)})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "artifacts/reports/style_comparison.csv", index=False)
    print(out.to_string(index=False))
    for name in ("words+bi+char", "minilm", "words+bi+char+minilm C=10"):
        print("\n" + name)
        print(hand[hand[name] != hand["expected"]][["id", "text", "expected", name]].to_string(index=False, header=False))


if __name__ == "__main__":
    main()
