# Smoke Monitor

![The dashboard: every camera view and day, compared with the view's own normal](assets/dashboard.jpg)

Is this factory smoking more than it normally does? Smoke Monitor watches fixed camera views of an industrial plant, tells smoke from steam, and compares how often each view sees smoke with the same view's other days.

It counts how much of the time smoke is visible. It does not measure emissions in tons or identify the gas, because a normal camera cannot see either.

## What it does

- **Finds smoke in video clips** with an R(2+1)D-18 network. Movement matters: on camera views it never trained on, the video model reaches F 0.85 and a single photo F 0.69.
- **Learns what is normal for each view**, since one view has smoke 78% of the time and another 1%.
- **Marks unusual days**: above 9 out of 10 of the view's other days and at least 15 points above its median.
- **Compares two periods** and says "can't tell" when the difference is within normal day-to-day swings.
- **Shows the evidence**: click any day and hour to play its smokiest clip.

<img src="assets/demo.gif" width="400" alt="A steam cloud with smoke score 0.07 next to faint smoke with score 0.95">

## Results

**Smoke detection**, on the six train/test splits of the RISE authors:

| Model                         | Mean F, 6 splits | F, later days | F, new camera views |
| ----------------------------- | ---------------- | ------------- | ------------------- |
| R(2+1)D-18                    | **0.850**        | 0.885         | 0.846               |
| Best model in the RISE paper  | 0.823            | 0.87          | 0.81                |
| ResNet-18, 18 frames averaged |                  | 0.811         | 0.741               |
| ResNet-18, one frame          |                  | 0.764         | 0.694               |

**Daily smoke share and alerts**, against people's labels on 255 view-days:

| Question                                                  | Result                                               |
| --------------------------------------------------------- | ---------------------------------------------------- |
| Average error of a view's daily smoke share               | 6.8 points                                           |
| Average error for the whole plant                         | 2.4 points                                           |
| Unusually smoky days found                                | 22 of 30, with 8 false alarms                        |
| Smallest rise found 80% of the time, 30 days on each side | about 20 points for the whole plant, 30 for one view |

### Limitations

- On two plants the model never trained on, F drops to 0.66. A new site needs a few hundred labelled clips.
- Smoke inside a thick steam cloud is often missed.
- The mark is relative: about one day in ten can get it at a plant that never changes.
- The data covers 28 days of the main plant between May 2018 and August 2019, so "normal" is known roughly.
- Each model was trained once per split. The lead over the published score is smaller than the day-to-day variation.

## How it works

1. **Detect.** `kaggle/detector` trains the video model on 12,567 labelled clips and two photo models as baselines.
2. **Score every clip.** `kaggle/days` scores all 96,349 clips. Each view is scored by a model that never trained on it.
3. **Smoke share.** `src/normal.py` counts the clips with smoke between 8:00 and 17:00. Fog and darkness are left out.
4. **Compare.** The same module judges each day against the view's other days, and compares two periods with a permutation test and a Welch confidence interval.
5. **Show.** `app` serves the results with FastAPI and React.

A segmentation model that outlines the smoke (`kaggle/outline`) was tested as well. It reaches F 0.39 on unseen cameras, but on the RISE views the outlined area does not separate smoky clips from clean ones (AUC 0.49, against 0.96 for the video model), so the dashboard does not use it.

## Running the dashboard

The clip scores and test results are in `results/`, so the dashboard runs without any training.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cd app/web
npm install
npm run build
cd ../..

python app/server.py             # http://127.0.0.1:8790
```

The video clips and the model weights are not in this repository. Without them the player stays empty and "Check a clip" cannot score anything. The next section shows how to create them.

## Reproducing the results

Training runs on Kaggle (2x T4). Replace the user name in the `kernel-metadata.json` files with your own, then push the jobs in this order. Wait for each one to finish before starting the next.

```bash
kaggle kernels push -p kaggle/rise_data     # download RISE
kaggle kernels push -p kaggle/detector      # train the smoke detector
kaggle kernels push -p kaggle/outline       # train the outline models
python kaggle/pack.py days --push           # score every clip
python kaggle/pack.py evidence --push       # smokiest clip of every hour
```

Download the output of each job into its `output` folder, for example:

```bash
kaggle kernels output <user>/smoke-detector-r2plus1d -p kaggle/detector/output
```

Unpack `evidence.tar` and copy `evidence.csv` into `outputs/evidence`. Save the RISE label file [`metadata_02242020.json`](https://github.com/CMU-CREATE-Lab/deep-smoke-machine/tree/master/back-end/data/dataset/2020-02-24) in `data/rise`. Then:

```bash
python src/collect_scores.py        # results/scores.csv.gz
python src/evaluate_detector.py     # results/detector.json
python src/check_detector.py        # results/detector_checks.json
python src/evaluate_outline.py      # results/outline.json
python src/compare_indicators.py    # results/indicators.json
python src/evaluate_alerts.py       # results/alerts.json, results/view_days.csv
```

## Data

| Dataset                                         | Contents                                                                               | License   |
| ----------------------------------------------- | -------------------------------------------------------------------------------------- | --------- |
| [RISE](https://doi.org/10.21942/uva.31752271)   | 96,349 clips of three plants near Pittsburgh, 12,567 of them labelled smoke / no smoke | CC0       |
| [IJmond](https://doi.org/10.21942/uva.31847188) | 900 images with outlined smoke                                                         | CC BY 4.0 |

- Hsu et al., "Project RISE: Recognizing Industrial Smoke Emissions", AAAI 2021.
- Hsu and Touska, "IJmond Industrial Smoke Segmentation Dataset", 2026.

The clips and images shown here are from RISE.

## License

The code is MIT licensed (see [LICENSE](LICENSE)). The datasets keep their own licenses.
