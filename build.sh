#!/bin/sh
# Собирает образ с выпущенной моделью: sh build.sh [папка выпуска]. Последняя строка вывода — тег.
set -e
cd "$(dirname "$0")"
CURRENT=artifacts/published/current
if [ -z "$1" ] && [ ! -f "$CURRENT/release.json" ]; then
  echo "Нет выпущенной модели. Запустите: python -m pipeline.steps publish" >&2; exit 1
fi
# Ссылку раскрываем, чтобы Docker скопировал сам выпуск
MODEL_DIR="${1:-artifacts/published/$(readlink "$CURRENT")}"
COMMIT="$(git rev-parse --short HEAD)"
[ -z "$(git status --porcelain)" ] || COMMIT="$COMMIT-dirty"
TAG="shop-ticket-router:$(basename "$MODEL_DIR")-$COMMIT"
docker build --build-arg MODEL_DIR="$MODEL_DIR" --build-arg GIT_COMMIT="$COMMIT" -t "$TAG" . >&2
echo "$TAG"
