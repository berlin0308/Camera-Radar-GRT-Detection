#!/bin/bash
# Page-cache watchdog for the pod's 60 GiB cgroup (10/14): when memory.current > 52 GiB, drop the clean pages of the
# big caches (posix_fadvise DONTNEED); never touches anon memory. Log: data_s4/logs/jobs/memwatch.log
source "$(dirname "${BASH_SOURCE[0]}")/lib/paths.sh"
cd "$CAPSTONE_ROOT/data_s4" || exit 1
while true; do
  cur=$(( $(cat /sys/fs/cgroup/memory.current) / 1073741824 ))
  if [ "$cur" -gt 48 ]; then
    n=$(python3 - <<'PY'
import os, glob
n=0
for pat in ["cache/fusion_bev/*/*/*/*/*/*.npy","cache/lidar_bev/*/*/*/*.npy","cache/radar_bev/*/*/*/*.npy","cache/camera_bev/*/*/*/*.npy","cache/grt_tokens/*/*/*/*/*.npy","cache/camera_depth/*/*/*/*.npy","iq1m/*/*/radar/*"]:
    for f in glob.glob(pat):
        try:
            fd=os.open(f,os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd); n+=1
        except OSError: pass
print(n)
PY
)
    echo "$(date '+%m-%d %H:%M') memory.current ${cur} GiB > 48: fadvised $n files -> $(( $(cat /sys/fs/cgroup/memory.current) / 1073741824 )) GiB"
  fi
  sleep 60
done
