#!/bin/bash
systemctl --user stop nsrec-raw nsrec-out nsrec-out2 nsfilter 2>&1
echo stopped
