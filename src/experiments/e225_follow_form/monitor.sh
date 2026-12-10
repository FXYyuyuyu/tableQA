#!/bin/bash
while true; do echo "$(date +%m-%d_%H:%M) $(free -m | awk '/内存|Mem/{print "RAM_used="$3"MB avail="$7"MB"}') swap=$(free -m | awk '/交换|Swap/{print $3}')MB $(nvidia-smi --query-gpu=index,memory.used,power.draw,temperature.gpu --format=csv,noheader | tr '\n' ' ')" >> /data/fxy/resource_monitor.log; sleep 60; done
