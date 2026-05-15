#!/bin/bash

if [ $# -lt 2 ]; then
    echo "Usage: $0 <gpu_id> <command_to_run>"
    exit 1
fi

GPU_ID=$1
shift
COMMAND="$@"
LOG_FILE="gpu_pwr_log.txt"
INTERVAL=0.5 

> "$LOG_FILE"

echo "Tracking Energy for GPU $GPU_ID..."
$COMMAND &
APP_PID=$!

# Start time in seconds (high precision)
START_TIME=$(date +%s.%N)

while kill -0 $APP_PID 2>/dev/null; do
    POWER=$(nvidia-smi -i $GPU_ID --query-gpu=power.draw --format=csv,noheader,nounits)
    if [[ ! -z "$POWER" ]]; then
        echo "$POWER" >> "$LOG_FILE"
    fi
    sleep $INTERVAL
done

wait $APP_PID
END_TIME=$(date +%s.%N)
DURATION=$(echo "$END_TIME - $START_TIME" | bc -l)

echo "------------------------------------------"

if [ -s "$LOG_FILE" ]; then
    stats=$(awk '
        BEGIN {sum=0; count=0; max=0}
        {
            sum += $1;
            count++;
            if($1 > max) max=$1;
        }
        END {
            if (count > 0) printf "%.2f %.2f", sum/count, max;
        }
    ' "$LOG_FILE")

    read avg_power peak_power <<< "$stats"

    # Energy Calculations
    # Joules = Average Watts * Seconds
    # Watt-hours = Joules / 3600
    joules=$(echo "$avg_power * $DURATION" | bc -l)
    wh=$(echo "$joules / 3600" | bc -l)
    kwh=$(echo "$wh / 1000" | bc -l)

    echo "Runtime:          $(printf "%.2f" $DURATION) seconds"
    echo "Peak Draw:        ${peak_power} W"
    echo "Average Draw:     ${avg_power} W"
    echo "------------------------------------------"
    echo "TOTAL CONSUMED:   $(printf "%.4f" $wh) Wh"
    echo "TOTAL (kWh):      $(printf "%.6f" $kwh) kWh"
    echo "------------------------------------------"
else
    echo "Error: No power data captured."
fi

rm "$LOG_FILE"