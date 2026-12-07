# Ion information extraction pipeline
Extracting ion information from spectrum data of each injection.

# Structure
```text
ion_pipeline/
|-- config.yaml      			# configure: NAS A/B path, prefix, threshold, Debug, run
(mode)
|-- train_cnn.py				# independent train: generate universal .pth weight
|-- run_pipeline.py				# main:	support --mode batch (offline) / --mode watch (online)
|-- core/
|	|-- __init__.py
|	|-- io_guard.py				# NAS A ready checking, .npz parsing, NAS B wirting CSV, status account
|	|-- cnn_detector.py			# step 1: unique model defination + preprocessing + inference interface (training / inference)
|	|-- baseline.py				# step 2a: accelerated BrPLS (downsampling in logarithmic domain + solving with banded matrices + interpolation)
|	|-- reconstruct.py			# step 2b: FFT-Ricker multiscale spectrum reconstruction + coarse peak detection
|	|-- decay_analyzer.py		# step 3: packaging preprocessing.py + IQ envelope extraction + decay chain pairwise fitting
|	|-- pipeline_worker.py		# single-input end-to-end pipeline (step 1 -> 2 -> 3) and saving debug output to disk
|-- external/
	|-- preprocessing.py		# preprocessing of the .data raw IQ file
|-- weights/
	|-- universal_ion_cnn.pth 	# CNN weights
```

## Detailed Step
1. step 0: load and spectrum average
2. step 1: universal CNN ion recognition
3. step 2: baseline estimation + spectrum reconstruction
4. step 3: presion ion information + decay extraction
