set -euo pipefail
job="$HOME/erllama-tp/nvfp4-WQRBsc"
h="$HOME/erllama-tp/ab-v110-20261130/harness"
recipe="$HOME/GLM-5.3-Flash-DGX-Sparks-1104"
p=$(cd "$(dirname "$0")" && pwd)
run_name=${p##*/}
[[ "$run_name" =~ ^gb10-q8-pack[.][a-zA-Z0-9]+$ ]]
cd "$job"
out="$p/window"; mkdir "$out"
exec >> "$out/window.log" 2>&1
cd "$recipe"
docker inspect --format '{{json .Config.Cmd}}' glm53-spark > "$out/deployed.json"
python3 -I "$h/deployment.py" deployed "$out/deployed.json"
idle=0
for ((i=0;i<60;i++)); do
 if curl -fsS --max-time 4 http://10.0.11.22:8020/health > "$out/health.json" && python3 -Ic 'import sys,json;v=json.load(open(sys.argv[1]))["live"];sys.exit(v["connections"]!=0 or v["waiting"]!=0)' "$out/health.json"; then idle=$((idle+1)); else idle=0; fi
 (( idle<3 )) || break
 sleep 3
done
(( idle>=3 )) || exit 75
finish(){
 rc=$?;trap - EXIT HUP TERM INT;set +e
 python3 -I "$job/inspect-own.py" stop
 ssh gx10-e25e.local python3 -I "$job/inspect-own.py" stop
 cd "$recipe" && ./start.sh > "$out/restoration.log" 2>&1 || rc=1
 docker inspect --format '{{json .Config.Cmd}}' glm53-spark > "$out/restored-cmd.json" && cmp "$out/deployed.json" "$out/restored-cmd.json" || rc=1
 curl -fsS --retry 2 --max-time 60 http://10.0.11.22:8020/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"GLM-5.3-Flash","messages":[{"role":"user","content":"Name one planet in one word."}],"temperature":0,"max_tokens":24,"chat_template_kwargs":{"enable_thinking":false}}' > "$out/restored.json" && python3 -Ic 'import json,sys;s=json.load(open(sys.argv[1]))["choices"][0]["message"]["content"];assert s.strip();print(s)' "$out/restored.json" || rc=1
 date -u;echo "$rc" > "$out/exit";exit "$rc"
}
trap finish EXIT;trap 'exit 143' HUP TERM INT
date -u; ./stop.sh
record(){
    date -u "+%FT%TZ $1 $2" >> "$out/phases"
}
record START map
map_rc=0
timeout -k 8 600 bash "$p/phase.sh" map "$out/map" > "$out/map.log" 2>&1 || map_rc=$?
record "$map_rc" map
cp "$p/map-r0.csv" "$out/rank0.csv"
ssh gx10-e25e.local "cat ~/erllama-tp/$run_name/map-r1.csv" > "$out/rank1.csv"
python3 -I "$p/gate.py" "$out" > "$out/decision.json"
width=$(python3 -Ic 'import sys,json;print(json.load(open(sys.argv[1]))["serving_width"])' "$out/decision.json")
(( map_rc == 0 )) || exit "$map_rc"
if (( width )); then
    for mode in stock serve; do
        record START "$mode"
        timeout -k 8 570 bash "$p/phase.sh" "$mode" "$out/$mode" "$width" > "$out/$mode.log" 2>&1
        record END "$mode"
    done
    cp "$p/serve-r0.csv" "$out/used-r0.csv"
    ssh gx10-e25e.local "cat ~/erllama-tp/$run_name/serve-r1.csv" > "$out/used-r1.csv"
    python3 -I "$p/http_check.py" "$out"
fi
