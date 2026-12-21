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

## Diagnose

1. Test results of specified .csv file
```Powershell
python -m offline_refine.plot_wide_window_compare \
	--out-dir OUTPUT_DIR \
	--data-dir DATA_DIR \
	--save-wide-npz \
	--pdf OUTPUT_DIR/all_shots.pdf
	--workers 4
```

2. Test difference between ion peaks within one shot according to the specified .csv file.
```Powershell
# 1. for only one shot
python offline_refine/analyze_raw_df_demo.py \
	--wide-dir OUTPUT_DIR/wide_stft_npz \
	--summary-csv OUTPUT_DIR/_refine_summary.csv \
	--refine-csv OUTPUT_DIR/<custom .csv name>_refined.csv
	--out-dir OUTPUT_DIR/raw_df_analysis
	--max-plots 1
# 2. for total 
python offline_refine/analyze_raw_df_demo.py \
python offline_refine/analyze_raw_df_demo.py \
	--wide-dir OUTPUT_DIR/wide_stft_npz \
	--summary-csv OUTPUT_DIR/_refine_summary.csv \
	--refine-csv OUTPUT_DIR/<custom .csv name>_refined.csv
	--out-dir OUTPUT_DIR/raw_df_analysis
```
