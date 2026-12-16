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

2. Full-data batch processing (skip unotable peak)
```Powershell
# no STFT output
python -m offline_refine.run_refine \
    --csv-dir CSV_DIR \
    --npz-dir NPZ_DIR \
    --data-dir DATA_DIR \
    --out-dir OUTPUT_DIR \
    --workers 4 --fast --stft-valid-only

# STFT output
python -m offline_refine.run_refine \
    --csv-dir CSV_DIR \
    --npz-dir NPZ_DIR \
    --data-dir DATA_DIR \
    --out-dir OUTPUT_DIR \
    --workers 4 --fast --save-stft --stft-valid-only
```


3. Run the program using the specified .csv file and output the spectral files (`OUTPUT_DIR/stft_npz/(seq_curr:04d)/`) before and after STFT correction.
```Powershell
python -m offline_refine.run_refine \
	--cust-csv-path <custom .csv path>
	--csv-dir CSV_DIR \
	--npz-dir NPZ_DIR \
	--data-dir DATA_DIR \
	--out-dir OUTPUT_DIR \
	--workers 2
```

## Diagose

1. Test results of specified .csv file
```Powershell
python -m offline_refine.plot_wide_window_compare \
	--out-dir <output .png path> \
	--data-dir DATA_DIR \
	--save-wide-npz \
	--pdf <output .pdf for total>
	--workers 4
```
