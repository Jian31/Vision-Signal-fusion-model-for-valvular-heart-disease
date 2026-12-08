# Binary training

## 1. Get the encoders

Install the dependencies and clone ECHONext-Mini from its official IntroECG repository.

```sh
python -m pip install -r requirements-training.txt
git clone --depth 1 https://github.com/PierreElias/IntroECG.git ../vsf-weights/IntroECG
```

Follow **Model: PULSE-7B** in the official PULSE README and place the checkpoint in `../vsf-weights/PULSE-7B/`. [ECHONext-Mini on GitHub](https://github.com/PierreElias/IntroECG/tree/master/7-EchoNext%20Minimodel) · [PULSE on GitHub](https://github.com/AIMedLab/PULSE)

## 2. Prepare the inputs

Use one [prepared folder](examples/clean_ecg/) per ECG. Put training records in `../train-ecgs/` and test records in `../test-ecgs/`. Keep each patient's records in one split.

Create `../train.csv` using your own record IDs. Here `label1` means normal ECG and `label2` means valvular disease.

```csv
record_id,label
case_a,label1
case_b,label2
```

For repeat recordings, add `patient_id`. For multiple sites, add `site_id`.

## 3. Train and predict

The final ECHONext block, a PULSE adapter and the fusion classifier train jointly for eight epochs.

```sh
python scripts/encode.py --records ../train-ecgs --weights ../vsf-weights --out ../train-features
python scripts/train.py fit --manifest ../train.csv --features ../train-features --weights ../vsf-weights --out ../runs/fusion.pt
python scripts/encode.py --records ../test-ecgs --weights ../vsf-weights --out ../test-features
python scripts/train.py predict --features ../test-features --weights ../vsf-weights --checkpoint ../runs/fusion.pt --out ../runs/predictions.csv
```

The output columns are `record_id,label1,label2`. The last two give the probability of each label.
