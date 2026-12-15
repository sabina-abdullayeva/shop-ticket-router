"""Сравнение признаков и моделей ТОЛЬКО на dev: python -m pipeline.compare"""
import pandas as pd
from scipy.sparse import csr_matrix, hstack

from app.encoder import MiniLMEncoder
from pipeline.features import build_classifier, build_features
from pipeline.metrics import routing_metrics
from pipeline.steps import ROOT, load_params

WORDS = {"words": {"words": "none"}, "words+bi+char": {"words": "none", "word_ngrams": 2, "char_ngrams": True},
         "stem_no_stop+bi+char": {"words": "stem_no_stop", "word_ngrams": 2, "char_ngrams": True}}
MODELS = [{"model": "logreg", "C": c, "balanced": b} for c in (1.0, 3.0, 10.0) for b in (False, True)]
MODELS += [{"model": "svc", "C": c} for c in (0.1, 1.0)] + [{"model": "nb"}]


def main() -> None:
    seed = load_params()["data"]["seed"]
    train, dev = (pd.read_csv(ROOT / f"data/processed/{n}.csv") for n in ("train", "dev"))
    emb = [csr_matrix(MiniLMEncoder().transform(d["text"])) for d in (train, dev)]
    feats = {"minilm": emb}
    for name, cfg in WORDS.items():
        vs = build_features(cfg)
        feats[name] = [hstack([v.fit_transform(train["text"]) for v in vs]).tocsr(),
                       hstack([v.transform(dev["text"]) for v in vs]).tocsr()]
        feats[name + "+minilm"] = [hstack([a, b]).tocsr() for a, b in zip(feats[name], emb)]
    rows = []
    for name, (a, b) in feats.items():
        for cfg in MODELS:
            if cfg["model"] == "nb" and "minilm" in name:
                continue  # NB не принимает отрицательные признаки
            clf = build_classifier(cfg, seed).fit(a, train["team"])
            proba = clf.predict_proba(b)
            m = routing_metrics(dev, clf.classes_[proba.argmax(1)], proba.max(1), 0.0)
            rows.append({"features": name, **cfg, **{k: m[k] for k in
                         ("abcd_macro_f1", "abcd_accuracy", "operator_recall", "care_recall")}})
    out = pd.DataFrame(rows).sort_values("abcd_macro_f1", ascending=False).round(4)
    out.to_csv(ROOT / "artifacts/reports/dev_comparison.csv", index=False)
    print(out.head(10).to_string(index=False))
    print("\nЛучшее по признакам:")
    print(out.groupby("features").head(1).to_string(index=False))
    print("\nЛучшее по модели:")
    print(out.groupby("model").head(1).to_string(index=False))


if __name__ == "__main__":
    main()
