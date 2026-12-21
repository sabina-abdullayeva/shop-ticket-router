#!/bin/sh
# Запускает образ и проверяет его: sh deploy.sh <тег>. Откат = запуск с прежним тегом.
# Если smoke-test не прошёл, сам возвращает версию, которая работала до этого.
[ -n "$1" ] || { echo "Укажите тег: sh deploy.sh shop-ticket-router:<выпуск>-<коммит>" >&2; exit 2; }
TAG="$1"; NAME="${ROUTER_NAME:-router}"; PORT="${ROUTER_PORT:-8000}"
cd "$(dirname "$0")" || exit 1
docker image inspect "$TAG" >/dev/null 2>&1 || { echo "Нет образа '$TAG'. Список: docker images shop-ticket-router" >&2; exit 2; }
mkdir -p logs
OLD="$(docker inspect -f '{{.Config.Image}}' "$NAME" 2>/dev/null)"

start() {
  # Логи старого контейнера сохраняем: по ним считается мониторинг
  docker logs "$NAME" >>logs/router.log 2>&1 && docker rm -f "$NAME" >/dev/null 2>&1
  docker run -d --name "$NAME" -p "127.0.0.1:$PORT:8000" --memory 512m --read-only --tmpfs /tmp \
    --cap-drop ALL --security-opt no-new-privileges --log-opt max-size=10m --log-opt max-file=3 "$1" >/dev/null || return 1
  RELEASE="${1#*:}"; RELEASE="${RELEASE%-dirty}"  # тег: <выпуск>-<коммит>
  python3 smoke.py "http://127.0.0.1:$PORT" "${RELEASE%-*}"
}
note() { echo "$(date -u +%FT%TZ) $*" | tee -a logs/deploys.log; }

if start "$TAG"; then note "deployed $TAG (было: ${OLD:-ничего})"; exit 0; fi
note "FAILED $TAG"
if [ -n "$OLD" ] && start "$OLD"; then note "restored $OLD"; fi
exit 1
