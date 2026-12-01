#!/bin/sh
# Keeps the CPU package long-term power limit (PL1, MMIO RAPL) out of the range that breaks the real-time audio chain.
# On this laptop something (firmware/EC or thermald; TLP has no RAPL settings) was found to drop it to 3 W, which pins every core near 0.4 GHz
# under load. On AC the limit is restored to 45 W when it is below 28 W. On battery the owner's TLP profile (power, no boost) stays in charge:
# only a limit below 12 W, which starves the chain, is lifted to a moderate 15 W. Every correction is logged (journal tag rapl-pl1-guard).
D=${RAPL_DIR:-/sys/class/powercap/intel-rapl-mmio:0}; AC=${AC_FILE:-/sys/class/power_supply/ADP1/online}
cur=$(cat "$D/constraint_0_power_limit_uw" 2>/dev/null) || exit 0
ac=$(cat "$AC" 2>/dev/null || echo 1)
if [ "$ac" = 1 ]; then MIN=28000000; WANT=45000000; src=AC; else MIN=12000000; WANT=15000000; src=battery; fi
if [ "$cur" -lt "$MIN" ]; then
  t=$(cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | sort -n | tail -1)
  echo "$src: PL1 was $((cur/1000000)) W (package temp ${t:-?} m°C), set to $((WANT/1000000)) W" | ${LOGGER:-systemd-cat -t rapl-pl1-guard -p warning}
  echo $WANT > "$D/constraint_0_power_limit_uw"
fi
