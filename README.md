# airpods-chew-counter

Chew counting from AirPods gyroscope data. Two methods: the BiteSense peak counter and a variant with adaptive peak spacing along the main jaw axis.

## Setup

```
pip install -r requirements.txt
jupyter notebook chew_counter.ipynb
```

The data folder `0_almonds/` goes next to the notebook (not included). Each session folder has `airpods_imu.csv`, `keyboard_annotations.csv` and optionally `manual_annotations.csv`.

## Results

Leave-one-session-out, 11 sessions, 636 chews.

| | BiteSense | Adaptive |
|---|---|---|
| MAE (chews) | 3.91 | 2.64 |
| MAPE | 6.4% | 4.8% |
| Worst session | 13 | 8 |

Not significant (p = 0.38).

`bitesense_chew_counter.py` runs the baseline on its own: `python bitesense_chew_counter.py 0_almonds --plots`
