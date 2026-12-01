#!/bin/sh
# Keep the CPU package long-term power limit (PL1) sane. On this laptop something (firmware/EC or thermald) drops the MMIO RAPL PL1 to 3 W,
# which pins all cores near 0.4 GHz under load and breaks the real-time audio chain. Restore it and log every correction (journal tag rapl-pl1-guard).
D=/sys/class/powercap/intel-rapl-mmio:0; MIN=28000000; WANT=45000000
cur=$(cat $D/constraint_0_power_limit_uw 2>/dev/null) || exit 0
if [ "$cur" -lt "$MIN" ]; then
  echo "PL1 was $((cur/1000000)) W, restoring $((WANT/1000000)) W" | systemd-cat -t rapl-pl1-guard -p warning
  echo $WANT > $D/constraint_0_power_limit_uw
fi
