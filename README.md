# Vision-Signal Fusion

ECHONext-Mini reads the reconstructed ECG signal. PULSE reads image crops from the same heartbeats. The model combines both with printed ECG measurements.

The binary task is **`label1` vs `label2`**, for example normal ECG vs valvular disease.

<a href="figures/fig1_b_signal_image_fusion_ep755.svg"><img src="figures/fig1_b_signal_image_fusion_ep755.svg" alt="Figure 1b. Vision-Signal Fusion architecture." width="900"></a>

[Manuscript Figure 1b (PDF)](figures/fig1_b_signal_image_fusion_ep755.pdf)

## Example ECG

<a href="examples/clean_ecg/raw.pdf"><img src="examples/clean_ecg/raw.png" alt="Original ECG waveform area with twelve leads, calibration pulses and a long lead II rhythm strip." width="720"></a>

| Input | Example |
| --- | --- |
| Signal | [Reconstructed 12-lead waveform](examples/clean_ecg/signal.npz) · [Original pixels on the left, reconstruction on the right](examples/clean_ecg/signal_qc.png) |
| Image | [De-identified waveform PDF](examples/clean_ecg/raw.pdf) · [Original waveform area](examples/clean_ecg/raw.png) · [Matching PULSE crops](examples/clean_ecg/pulse_crops.png) |
| Measurements | Heart rate (bpm), PR/QRS/QT/QTc (ms), P/QRS/T axes (degrees), RV5/SV1 (mV). Empty fields indicate unreported values. [CSV](examples/clean_ecg/structural.csv) |

Rebuild the example on CPU with Python 3.10 or later.

```sh
python -m pip install -r requirements.txt
python scripts/make_example.py
```

For model setup, training and prediction, see the [binary training guide](TRAINING.md).
