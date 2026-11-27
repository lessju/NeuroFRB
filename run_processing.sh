INPUT=/local_storage/nc_frb/updated_simualted_frbs/

source .venv/bin/activate

# Θ = 5.0
./scripts/ram_guard.sh 75 python scripts/filterbank/batch_run_pipeline.py \
    "$INPUT" comparisons/binary_thr5/ \
    -j 64 --encode-mode delta --encoder-thr 1.5 \
    --leaf-threshold 2 --internal-threshold 2 \
    --threshold 5.0 --binary-noise-floor 0.2 \
    --zero-dm-threshold 5.0 --min-pulse-width 4 --multi-rate

# Θ = 6.0
./scripts/ram_guard.sh 75 python scripts/filterbank/batch_run_pipeline.py \
    "$INPUT" comparisons/binary_thr6/ \
    -j 64 --encode-mode delta --encoder-thr 1.5 \
    --leaf-threshold 2 --internal-threshold 2 \
    --threshold 6.0 --binary-noise-floor 0.2 \
    --zero-dm-threshold 5.0 --min-pulse-width 4 --multi-rate

# Θ = 7.0  (fresh re-run of the operating point for a consistent completeness-vs-FP curve)
./scripts/ram_guard.sh 75 python scripts/filterbank/batch_run_pipeline.py \
    "$INPUT" comparisons/binary_thr7/ \
    -j 64 --encode-mode delta --encoder-thr 1.5 \
    --leaf-threshold 2 --internal-threshold 2 \
    --threshold 7.0 --binary-noise-floor 0.2 \
    --zero-dm-threshold 5.0 --min-pulse-width 4 --multi-rate

# Θ = 8.0
./scripts/ram_guard.sh 75 python scripts/filterbank/batch_run_pipeline.py \
    "$INPUT" comparisons/binary_thr8/ \
    -j 64 --encode-mode delta --encoder-thr 1.5 \
    --leaf-threshold 2 --internal-threshold 2 \
    --threshold 8.0 --binary-noise-floor 0.2 \
    --zero-dm-threshold 5.0 --min-pulse-width 4 --multi-rate

# Θ = 9.0
./scripts/ram_guard.sh 75 python scripts/filterbank/batch_run_pipeline.py \
    "$INPUT" comparisons/binary_thr9/ \
    -j 64 --encode-mode delta --encoder-thr 1.5 \
    --leaf-threshold 2 --internal-threshold 2 \
    --threshold 9.0 --binary-noise-floor 0.2 \
    --zero-dm-threshold 5.0 --min-pulse-width 4 --multi-rate
