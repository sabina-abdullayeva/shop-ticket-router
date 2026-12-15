#!/bin/sh
# Загрузка данных и модели эмбеддингов. Ревизии закреплены.
set -e
cd "$(dirname "$0")"
HF=https://huggingface.co
ABCD=https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data
CLINC=$HF/datasets/clinc/clinc_oos/resolve/155b9c710419136e17307b80d0a13e68cd46b4ec/plus
BITEXT=$HF/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/430d1a89bd93bd1fa23c16f29dd53e73f0087443
MINILM=$HF/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41
get() { [ -s "$1" ] || { curl -fsSL --create-dirs -o "$1.part" "$2" && mv "$1.part" "$1"; }; }
get data/raw/abcd.json.gz "$ABCD/abcd_v1.1.json.gz"
for s in train validation test; do get "data/raw/clinc_$s.parquet" "$CLINC/$s-00000-of-00001.parquet"; done
get data/raw/bitext.csv "$BITEXT/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
get data/minilm/model.onnx "$MINILM/onnx/model.onnx"
get data/minilm/tokenizer.json "$MINILM/tokenizer.json"
