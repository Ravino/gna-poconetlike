#!/bin/bash
# usage: lab-preset.sh NAME   -- switches the live studio chain (scarlett_in1_studio_capture) to a tone preset, live, no restart.
# names: foam | radio | tube | base | warm1 | warm2 | dense | revert-base     (base = what is stored in 70-scarlett-input1-studio.conf)
D=$(dirname "$(readlink -f "$0")")
case "$1" in
 base|revert-base) "$D/lab-set.sh" chest:Gain 0 mud:Gain -2.5 pres:Gain 0 air:Gain 0 "valve:Distortion level" 0 \
   "comp:Attack threshold (G)" 0.12 comp:Ratio 2.0 "comp:Makeup gain (G)" 1.8 ;;
 warm1) "$D/lab-set.sh" chest:Gain 2.0 mud:Gain -3.0 pres:Gain 1.5 air:Gain 1.5 "valve:Distortion level" 0.10 \
   "comp:Attack threshold (G)" 0.12 comp:Ratio 2.0 "comp:Makeup gain (G)" 1.8 ;;
 warm2) "$D/lab-set.sh" chest:Gain 3.5 mud:Gain -3.5 pres:Gain 2.0 air:Gain 2.0 "valve:Distortion level" 0.18 \
   "comp:Attack threshold (G)" 0.10 comp:Ratio 2.2 "comp:Makeup gain (G)" 1.9 ;;
 dense) "$D/lab-set.sh" chest:Gain 3.0 mud:Gain -2.5 pres:Gain 2.5 air:Gain 1.0 "valve:Distortion level" 0.28 \
   "comp:Attack threshold (G)" 0.08 comp:Ratio 2.8 "comp:Makeup gain (G)" 2.1 ;;
 foam) "$D/lab-set.sh" chest:Gain 4.0 mud:Gain -4.0 pres:Gain 1.0 air:Gain 1.0 "valve:Distortion level" 0.20 "valve:Distortion character" 0.3 \
   "comp:Attack threshold (G)" 0.09 comp:Ratio 2.5 "comp:Attack time (ms)" 25 "comp:Release time (ms)" 160 "comp:Makeup gain (G)" 1.9 ;;
 radio) "$D/lab-set.sh" chest:Gain 3.0 mud:Gain -3.0 pres:Gain 3.0 air:Gain 2.5 "valve:Distortion level" 0.25 "valve:Distortion character" 0.3 \
   "comp:Attack threshold (G)" 0.07 comp:Ratio 3.2 "comp:Attack time (ms)" 15 "comp:Release time (ms)" 120 "comp:Makeup gain (G)" 2.2 ;;
 tube) "$D/lab-set.sh" chest:Gain 3.0 mud:Gain -3.0 pres:Gain 1.0 air:Gain 0.5 "valve:Distortion level" 0.40 "valve:Distortion character" 0.5 \
   "comp:Attack threshold (G)" 0.10 comp:Ratio 2.2 "comp:Attack time (ms)" 20 "comp:Release time (ms)" 150 "comp:Makeup gain (G)" 1.9 ;;
 intimate) "$D/lab-set.sh" chest:Gain 5.5 mud:Gain -3.0 pres:Gain -0.5 air:Gain 2.5 "valve:Distortion level" 0.25 "valve:Distortion character" 0.4 \
   "comp:Attack threshold (G)" 0.09 comp:Ratio 2.4 "comp:Attack time (ms)" 28 "comp:Release time (ms)" 180 "comp:Makeup gain (G)" 1.8 ;;
 *) echo "usage: $0 base|warm1|warm2|dense|foam|radio|tube|intimate"; exit 1 ;;
esac
