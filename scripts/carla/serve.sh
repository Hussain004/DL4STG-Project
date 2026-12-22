#!/bin/bash
# Start the CARLA 0.9.16 server in the background on the lab machine.
#   serve.sh nullrhi [PORT]    physics only, no rendering, no GPU (for the closed-loop numbers)
#   serve.sh render  [PORT]    off-screen rendering on the GPU (for the video; do NOT start it beside a running training queue). QUALITY=Low|Epic (default Epic)
# Log: server_PORT.log next to the CARLA_0.9.16 folder. Stop it by PID (see the last line printed), never with pkill -f.
MODE=${1:-nullrhi}; PORT=${2:-2000}
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT/CARLA_0.9.16" || exit 1
if [ "$MODE" = nullrhi ]; then ARGS="-nullrhi"; else ARGS="-RenderOffScreen -vulkan -quality-level=${QUALITY:-Epic}"; fi
( setsid nohup nice -n 10 ./CarlaUE4.sh $ARGS -carla-rpc-port=$PORT < /dev/null > "$ROOT/server_$PORT.log" 2>&1 & )
sleep 15
ps -eo pid,etimes,cmd | grep "CarlaUE4-Linux-Shipping" | grep -v grep | grep -- "-carla-rpc-port=$PORT" | cut -c1-120
echo "log: $ROOT/server_$PORT.log"
