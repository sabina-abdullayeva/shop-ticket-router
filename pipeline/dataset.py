"""Сборка train/dev/test из ABCD, CLINC и Bitext."""
import gzip
import json
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from app.model import clean

SMALLTALK = re.compile(r"^(hi|hello|hey|yes|no|ok|okay|sure|thanks|thank you|great)\b[\s,.!]*", re.I)
ID_LINE = re.compile(r"^\W*(full )?(name|user ?name|account( id)?|order( id)?|e-?mail|phone|zip)\b.{0,15}[:#]", re.I)


def abcd_team(flow: str, subflow: str, mapping: dict, exclude: list) -> str | None:
    key = f"{flow}/{subflow}"
    if key in exclude:
        return None
    for pattern in (key, f"{flow}/*"):
        for team, keys in mapping.items():
            if pattern in keys:
                return team
    return None


def first_message(conversation: dict) -> str:
    """Первые две содержательные реплики покупателя без его личных данных."""
    personal, order = conversation["scenario"]["personal"], conversation["scenario"].get("order", {})
    secrets = [personal.get(k) for k in ("customer_name", "email", "phone", "username", "account_id")]
    secrets += [order.get(k) for k in ("street_address", "full_address", "order_id", "zip_code")]
    secrets += str(personal.get("customer_name", "")).split()
    secrets = sorted({str(s).strip() for s in secrets if s and len(str(s).strip()) > 1}, key=len, reverse=True)
    parts = []
    for text in [t for who, t in conversation["original"] if who == "customer"][:4]:
        if ID_LINE.match(text):
            continue
        for secret in secrets:
            text = re.sub(rf"(?<!\w){re.escape(secret)}(?!\w)", " ", text, flags=re.I)
        text = re.sub(r"\b(my name is|this is|i am|i'm|it's)\s*(?=[.,!]|$)", " ", clean(text))
        text = re.sub(r"\s+", " ", SMALLTALK.sub("", text.strip())).strip(" .,!")
        if len(text.split()) >= 4:
            parts.append(text)
        if len(parts) == 2:
            break
    return ". ".join(parts)


def load_abcd(path: Path, params: dict) -> dict[str, pd.DataFrame]:
    out = {}
    for split, conversations in json.load(gzip.open(path)).items():
        rows = []
        for c in conversations:
            s = c["scenario"]
            team = abcd_team(s["flow"], s["subflow"], params["abcd"], params["abcd_exclude"])
            if team:
                rows.append({"text": first_message(c), "team": team, "intent": s["subflow"], "source": "abcd"})
        out[split] = pd.DataFrame(rows)
    return out


def load_clinc(path: Path, allowed: list) -> pd.DataFrame:
    names = json.loads(pq.read_schema(path).metadata[b"huggingface"])["info"]["features"]["intent"]["names"]
    unknown = set(allowed) - set(names)
    if unknown:
        raise ValueError(f"Нет таких тем CLINC: {sorted(unknown)}")
    df = pd.read_parquet(path)
    df["intent"] = df["intent"].map(lambda i: names[i])
    df = df[df["intent"].isin(allowed)]
    return pd.DataFrame({"text": df["text"].map(clean), "team": "operator", "intent": df["intent"], "source": "clinc"})


def load_bitext(path: Path, params: dict) -> dict[str, pd.DataFrame]:
    to_team = {i: t for t, intents in params["bitext"].items() for i in intents}
    cfg = params["data"]
    df = pd.read_csv(path, usecols=["instruction", "intent"])
    df = pd.DataFrame({"text": df["instruction"].map(clean), "team": df["intent"].map(to_team),
                       "intent": df["intent"], "source": "bitext"}).drop_duplicates("text")
    parts = {"train": [], "dev": [], "test": []}
    for intent, group in df.groupby("intent"):
        care = to_team[intent] == "care"
        n = cfg["bitext_care_per_intent"] if care else cfg["bitext_per_intent"]
        group = group.sample(frac=1, random_state=cfg["seed"])
        parts["train"].append(group[:n])
        if care:  # для остальных команд dev и test берём только из ABCD
            parts["dev"].append(group[n:n + 25])
            parts["test"].append(group[n + 25:n + 50])
    return {k: pd.concat(v) for k, v in parts.items()}


def build(raw: Path, params: dict) -> dict[str, pd.DataFrame]:
    abcd = load_abcd(raw / "abcd.json.gz", params)
    bitext = load_bitext(raw / "bitext.csv", params)
    seed, seen, out = params["data"]["seed"], set(), {}
    # Порядок важен: повтор фразы остаётся в test, затем в dev, и только потом в train.
    for split, clinc_name in (("test", "test"), ("dev", "validation"), ("train", "train")):
        clinc = load_clinc(raw / f"clinc_{clinc_name}.parquet", params["clinc_operator"])
        if split == "train":
            clinc = clinc.sample(min(len(clinc), params["data"]["clinc_train"]), random_state=seed)
        df = pd.concat([abcd[split], clinc, bitext[split]])
        df = df[df["text"].str.len() > 0].drop_duplicates("text")
        df = df[~df["text"].isin(seen)]
        seen |= set(df["text"])
        out[split] = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return out
