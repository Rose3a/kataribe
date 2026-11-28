#!/bin/bash
# stop_server.sh PORT : kill whatever listens on PORT (our own test servers only: 50133 / 50134)
PORT=$1
case "$PORT" in 50133|50134) ;; *) echo "refusing port $PORT"; exit 1;; esac
for pid in $(netstat -ano | grep "127.0.0.1:$PORT " | grep LISTENING | awk '{print $5}' | sort -u); do
  echo "killing pid $pid on $PORT"; taskkill //F //T //PID $pid
done
