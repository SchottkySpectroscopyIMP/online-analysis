# Ion information extraction pipeline
Extracting ion information from spectrum data of each injection.

# Pipeline structure
```text
ion_pipeline/
|-- config.yaml      			# configure: NAS A/B path, prefix, threshold, Debug, run
(mode)
|-- train_cnn.py				# independent train: generate universal .pth weight
|-- run_pipeline.py				# main:	support --mode batch (offline) / --mode watch (online)
(test)
|-- eval_cnn.py					# testing CNN model
|-- test_phase3.py				# testing step 2
|-- diagnose_decay.py			# testing step 3
|-- core/
|	|-- __init__.py
|	|-- cnn_detector.py			# step 1: unique model defination + preprocessing + inference interface (training / inference)
|	|-- baseline.py				# step 2a: accelerated BrPLS (downsampling in logarithmic domain + solving with banded matrices + interpolation)
|	|-- reconstruct.py			# step 2b: FFT-Ricker multiscale spectrum reconstruction + coarse peak detection
|	|-- decay_analyzer.py		# step 3: packaging preprocessing.py + IQ envelope extraction + decay chain pairwise fitting
|	|-- io_guard.py				# NAS A ready checking, .npz parsing, NAS B wirting CSV, status account
|	|-- pipeline_worker.py		# single-input end-to-end pipeline (step 1 -> 2 -> 3) and saving debug output to disk
|-- external/
|	|-- __init__.py
|	|-- preprocessing.py		# preprocessing of the .data raw IQ file
|-- weights/
	|-- universal_ion_cnn.pth 	# CNN weights
```

## Pipeline Step
1. step 0: load and spectrum average
2. step 1: universal CNN ion recognition
3. step 2: baseline estimation + spectrum reconstruction
4. step 3: presion ion information + decay extraction

## Usage
- test each step:
1. step 1: 
```powershell
# 1. training injection .npz files (perfer detector 82) to generate universal model .pth 
python train_cnn \ 
	--dataset dir_csv:/path/to/injection_spectrogram_folder \
	--output weights/universal_ion_cnn.pth
# 2. using another setting of injection .npz files (perfer detector 84) to test the model
python eval_cnn.py \
	--model weights/universal_ion_cnn.pth \
	--csv labels_anotherSetting.csv \
	--data-dir /path/to/injection_spectrogram_another_folder \
	--out-csv eval_anotherSetting_zeroshot.csv
```
2. step 2:
```powershell
python test_phase3.py \
	--npz /path/to/injection_spectrogram.npz \
	--lam 1e8
```
3. step 3:
```powershell
python diagnose_decay.py \
	--npz /path/to/injection_spectrogram.npz \
	--data-dir /path/to/data-dir \
	--span-khz 20 \
	--output diag_injection.png
```
4. step 1->2-3:
```powershell
# test the first 3 .data files & debug
python run_pipeline.py \ 
	--config config.yaml\
	--mode batch \
	--seq-range 0 2 \
	--debug
```

- offline:
```powershell
python run_pipeline.py --config config.yaml --mode batch
```

- online:
```powershell
python run_pipeline.py --config config.yaml --mode watch
```
