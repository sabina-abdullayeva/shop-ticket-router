"""Сборка модели из конфигурации. Функции на уровне модуля, чтобы joblib мог их сохранить."""
import re

import snowballstemmer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC

from app.encoder import MiniLMEncoder

STEMMER = snowballstemmer.stemmer("english")
# Короткий список: слова вроде "not", "where", "back" важны для смысла и сюда не входят.
STOP = set("a an the to of for my me i you your is are it this that and or in on at with please".split())


def stem_words(text: str) -> list[str]:
    return STEMMER.stemWords(re.findall(r"[a-z0-9]+", text))


def stem_no_stop(text: str) -> list[str]:
    return STEMMER.stemWords([w for w in re.findall(r"[a-z0-9]+", text) if w not in STOP])


def build_features(cfg: dict) -> list:
    """words: none | stem | stem_no_stop | off; char_ngrams и minilm добавляют свои признаки."""
    parts, words = [], cfg.get("words", "none")
    if words != "off":
        tokenizer = {"none": None, "stem": stem_words, "stem_no_stop": stem_no_stop}[words]
        extra = {"tokenizer": tokenizer, "token_pattern": None} if tokenizer else {}
        parts.append(TfidfVectorizer(sublinear_tf=True, ngram_range=(1, cfg.get("word_ngrams", 1)), **extra))
    if cfg.get("char_ngrams"):
        parts.append(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True))
    if cfg.get("minilm"):
        parts.append(MiniLMEncoder())
    return parts


def build_classifier(cfg: dict, seed: int):
    kind, c = cfg.get("model", "logreg"), cfg.get("C", 1.0)
    weight = "balanced" if cfg.get("balanced") else None
    if kind == "logreg":
        return LogisticRegression(C=c, class_weight=weight, max_iter=3000, random_state=seed)
    if kind == "svc":  # у LinearSVC нет вероятностей, поэтому калибруем
        return CalibratedClassifierCV(LinearSVC(C=c, class_weight=weight, random_state=seed), cv=3)
    if kind == "nb":
        return ComplementNB()
    raise ValueError(f"Неизвестная модель: {kind}")


def build_pipeline(cfg: dict, seed: int):
    return make_pipeline(make_union(*build_features(cfg)), build_classifier(cfg, seed))
