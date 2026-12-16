# airpods-chew-counter

Chew counting from AirPods gyroscope data. Peaks on the band-passed rotationRateZ axis, with a minimum gap between chews and an optional rhythm check that only keeps peaks where the signal repeats at a chewing rate (0.4 to 1.25 s per cycle), to suppress talking and head movements.

## Setup

```
pip install -r requirements.txt
jupyter notebook chew_counter.ipynb
```

The data folder `0_almonds/` goes next to the notebook (not included). Each session folder has `airpods_imu.csv` and `keyboard_annotations.csv`.

`ground_truth/` has the chew times for each session, taken from the webcam video.

## Results

Leave-one-session-out, 11 sessions, 636 chews in the video.

| | |
|---|---|
| Mean error | 2.64 chews (5.0%) |
| Worst session | 6 chews |
| Correlation with video count | 0.98 |

## New recordings

`count_file(path, settings, start, stop)` counts chews in any `airpods_imu.csv`. `count_imu(t, gyro, **settings)` takes time in seconds and an N x 3 gyro array.
