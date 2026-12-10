#!/bin/zsh
set -eu
base=${0:A:h}
source_dist="$base/dist"
export EKO_PORT="${EKO_PORT:-43155}"
if [[ "$EKO_PORT" != <1-65535> || ! -f "$source_dist/index.html" ]]; then
  print -u2 'Comprueba el puerto y extrae el ZIP completo antes de abrir este archivo.'
  exit 1
fi
export EKO_RUNTIME
EKO_RUNTIME=$(mktemp -d -t eko-offline)
server_pid=''
finish() {
  local result=$?
  if [[ -n "$server_pid" ]]; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
  if (( result != 0 )) && [[ -s "$EKO_RUNTIME/apache-error.log" ]]; then
    /usr/bin/tail -n 12 "$EKO_RUNTIME/apache-error.log" >&2
  fi
  /bin/rm -rf -- "$EKO_RUNTIME"
}
trap finish EXIT
trap 'exit 0' INT TERM HUP
# macOS protects Desktop and Documents from the system httpd. Serve a private temporary copy.
export EKO_DIST="$EKO_RUNTIME/dist"
/bin/cp -R "$source_dist" "$EKO_DIST"
/bin/cp "$base/servidor.conf" "$EKO_RUNTIME/servidor.conf"
/usr/sbin/httpd -t -f "$EKO_RUNTIME/servidor.conf"
/usr/sbin/httpd -DFOREGROUND -f "$EKO_RUNTIME/servidor.conf" &
server_pid=$!
url="http://127.0.0.1:$EKO_PORT"
for attempt in {1..40}; do
  if ! kill -0 "$server_pid" 2>/dev/null; then
    print -u2 "El servidor local terminó antes de responder en $url."
    exit 1
  fi
  if [[ -s "$EKO_RUNTIME/httpd.pid" ]] && /usr/bin/curl --noproxy '*' --fail --silent "$url/" -o /dev/null; then
    print "EKO-OPENAI está disponible en $url. Cierra esta ventana o pulsa Ctrl+C para terminar."
    if [[ "${1:-}" != "--sin-abrir" ]]; then /usr/bin/open "$url"; fi
    wait "$server_pid"
    exit $?
  fi
  sleep 0.1
done
print -u2 'El servidor no respondió a tiempo.'
exit 1
