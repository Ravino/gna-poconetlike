#!/bin/bash
systemctl --user stop nsfilter 'nsrec-*' 2>&1
systemctl --user reset-failed 2>/dev/null
echo stopped
