#!/usr/bin/env bash
# Three new simulator runs of the study's images (Deviations entry of 22 December 2026, "the three images are
# run again in the simulator"). Local only: no build, no push, no submission, no rig. Order: droid, polaris, mix.
# A try counts if chain_refn.sh exits 0 (rl_done.py: each client holds each task once and ended with exit code 0)
# and the six client folders hold 240 episode records, all with a success mark. Each arm has two tries, NAME and
# NAME-b; the first that counts is the arm's run. Each try has a time limit of 17 hours, set when it starts. The
# decision to try again is made here, by these checks alone, and is written with the try's end line. The log is
# the record: the run of an arm is the first try whose end line says "counts".
# Every try that is started is written to the queue's log before it starts, so a queue that is started again
# (after a failure of the machine, or after the stop file) goes on with the tries that are left: a try that was
# started and has no end line that says "counts" is used up, also when it was cut short or could not be checked.
# A file logs/sim3-stop ends the queue before the next try. Only one queue runs at a time (lock file).
set -u
cd ~/workspace/phail || exit 1
O=logs/sim3-q.out
R=kcsgoodboy/molmobot-droid
exec 9> logs/sim3-q.lock
flock -n 9 || { echo "another sim3 queue is running; not starting" >&2; exit 2; }
if [ -e $O ] && ! cat $O > /dev/null 2>&1; then echo "the queue's log cannot be read; not starting" >&2; exit 3; fi
say() { echo "$*" >> $O || exit 3; }
check() {
  [ "$(sha256sum chain_refn.sh | cut -c1-64)" = 9869a5f5dc18d2e0051309cbb9f47465ebf88bd8dd76a1c3297b99cc0c4b05e8 ] &&
  [ "$(sha256sum rl_done.py | cut -c1-64)" = 2466cc8552f259a34146848356e4720a0dc9ee5cdc7586789275754f94a9a243 ] &&
  [ "$(sha256sum results/new40.json | cut -c1-64)" = aae76fd86afa54fdc35046e538cbdce27fde18a6f7771977578b2f3fc610d9ea ] &&
  [ "$(sha256sum rlproxy-ab8/proxy_entry.sh | cut -c1-64)" = d08bc9ffff6e8bc90f6c68358fc63d1cb77ffd37f6ab19a03f54025cc6b7cd9b ]
}
used() { grep -q "^QRUN start $1 " $O 2>/dev/null; }
counted() { grep -q "^QRUN end $1 .* VERDICT counts\$" $O 2>/dev/null; }
stopped() { [ -e logs/sim3-stop ] && { say "stop file found; queue ends before $1"; exit 0; }; }
# the episode records of a try, counted as sim_compare.py reads them: every static.json two folders below a client
count() { python3 -I -c 'import json, os, sys
n = m = 0
for k in range(1, 7):
    c = os.path.expanduser("~/evals/robolab/%s-%d" % (sys.argv[1], k))
    for a in (os.listdir(c) if os.path.isdir(c) else []):
        d = os.path.join(c, a)
        for b in (os.listdir(d) if os.path.isdir(d) else []):
            p = os.path.join(d, b, "static.json")
            if os.path.isfile(p):
                n += 1
                try:
                    m += type(json.load(open(p)).get("eval.success")) is bool
                except Exception:
                    pass
print(n, m)' "$1" 2>/dev/null; }
one() { local arm=$1 name=$2 dg=$3 i t0 rc n marks v
  # nothing before the "QRUN start" line uses up a try
  stopped $name
  for i in $(seq 1 60); do [ -z "$(docker ps -q)" ] && break; sleep 30; done
  stopped $name
  [ -z "$(docker ps -q)" ] || { say "a container is still running; queue stops before $name"; exit 1; }
  [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ] || { say "the GPU is in use; queue stops before $name"; exit 1; }
  check || { say "a launcher file is not the declared one; queue stops before $name"; exit 1; }
  docker image inspect -f '{{json .RepoDigests}}' $R:sim3-$arm 2>/dev/null | grep -q "sha256:$dg" || { say "$R:sim3-$arm is not the registered image of $arm; queue stops"; exit 1; }
  for i in 1 2 3 4 5 6; do [ -e ~/evals/robolab/$name-$i ] && { say "$name has a folder but no start line; queue stops"; exit 1; }; done
  : > logs/chain-$name.out || { say "cannot write the output file of $name; queue stops"; exit 1; }
  stopped $name
  t0=$(date -u +%s)
  say "QRUN start $name ($arm, sha256:$dg) $(date -u +%FT%TZ)"
  bash chain_refn.sh 6 sim3-$arm $name $(date -u -d '+17 hours' +%FT%TZ) > logs/chain-$name.out 2>&1 9>&-
  rc=$?
  read -r n marks <<< "$(count $name)"
  v=failed; [ $rc = 0 ] && [ "${n:-0}" = 240 ] && [ "${marks:-0}" = 240 ] && v=counts
  say "QRUN end $name rc $rc episodes ${n:-0} with a success mark ${marks:-0}, $(( ($(date -u +%s) - t0) / 60 )) min $(date -u +%FT%TZ); $(grep -E '^(COMPLETE|NOT COMPLETE)' logs/chain-$name.out | tail -1 | tr -d '\r'); server tracebacks $(grep -c Traceback logs/server-$name.log 2>/dev/null || true) VERDICT $v"
  [ $v = counts ]
}
arm() { local a=$1 dg=$2 try
  for try in rl-sim3-$a rl-sim3-$a-b; do
    counted $try && { say "$a: $try counts (from an earlier start of the queue)"; return; }
  done
  for try in rl-sim3-$a rl-sim3-$a-b; do
    used $try && { say "$a: $try was started before and did not count; it is used up"; continue; }
    one $a $try $dg && return
  done
  say "NORUN $a"
}
say "sim3 queue start $(date -u +%FT%TZ)"
arm droid de9b772c9fbf419cdfb10dce7d3dbf6798f9c1c69a9eb77094e7e32e0fd71b02
arm polaris 0c081d88f868377c106105c14b5b4d5274d9edb87409d5a6b1f05753e3679f1b
arm mix 78ee39a1902f2d77da5ceaa0c4ede8cdef2332014a311dfe61cc3b2aded621b2
say "sim3 queue ENDED $(date -u +%FT%TZ)"
echo done > logs/sim3-q.done
