# Magnetic Field Correction

Correcting the wobble in the ion revolution frequency within a single injection caused by magnetic field fluctuations

## Usage

1. Small-scale test run (to verify the path mappings for `.csv`, `.npz`, and .data, as well as the output column format and speed)
```Powershell
python -m offline_refine.run_refine \
    --csv-dir CSV_DIR \
    --npz-dir NPZ_DIR \
    --data-dir DATA_DIR \
    --out-dir OUTPUT_DIR \
    --seq-range START_IND END_IND \
    --workers 2
```

2. Full-data batch processing (We recommend adding `--fast` on the server and setting `--workers` to 4; this skips repeated demodulation before correction and doubles throughput immediately.)
```Powershell
python -m offline_refine.run_refine \
    --csv-dir CSV_DIR \
    --npz-dir NPZ_DIR \
    --data-dir DATA_DIR \
    --out-dir OUTPUT_DIR \
    --workers 4 --fast
```

3. Run the program using the specified .csv file and output the spectral files (`OUTPUT_DIR/stft_npz/`) before and after STFT correction.
```Powershell
python -m offline_refine.run_refine \
	--cust-csv-path <custom .csv path>
	--csv-dir CSV_DIR \
	--npz-dir NPZ_DIR \
	--data-dir DATA_DIR \
	--out-dir OUTPUT_DIR \
	--workers 2 --fast
```
