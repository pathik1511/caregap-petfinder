# CareGap

Priced care asks and a fair sponsor match for rescue pets. Entry for the [PetFinder.my AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good) hackathon.

- **Rescuers** turn a listing into a line-item ask (vaccination, deworming, sterilisation) at SPCA Selangor clinic prices. Sterilisation money for animals under 4 months is held until they are old enough.
- **A long-stay model** estimates the chance a pet is still unadopted after 100 days. It runs in the visitor's browser (`app/model.js` + `app/model.json`): no server, no API cost.
- **Sponsors** set a monthly match budget. It is split between individual rescuers, small groups and shelters by predicted long-stay need, then spent on the highest-risk asks.
- **Money is paid to the clinic** against the line items.

Demo: payments are simulated, sponsors are invented, and demo animals are synthetic.

## Run the demo locally
```
cd app && python -m http.server 8000
```
Open http://localhost:8000.

## Reproduce the analysis
1. Download the [Adoption Prediction data](https://www.kaggle.com/competitions/petfinder-adoption-prediction/data) and unzip it into `data/adoption/` (so `data/adoption/train/train.csv` exists). Competition data is not included in this repository.
2. `pip install scikit-learn pandas numpy`
3. Run `notebooks/caregap_analysis.ipynb`, or the scripts in `src/` from the repository root.
4. `node src/parity_check.js` checks the browser scorer against scikit-learn (needs `logs/parity_sample.json` from `src/export_model.py`).

## Key results (rescuer-grouped 5-fold cross-validation)
| | Value |
|---|---|
| Long-stay model AUC (gradient boosting) | 0.746 (95% CI 0.732 to 0.760) |
| Logistic baseline AUC | 0.676 |
| Same model with random (leaky) folds | 0.774 |
| Browser vs Python max difference | 0.0000025 |

Results files are in `results/`. Costs and sources: `results/cost_model.md`.

## Licence
Code: MIT. Documentation: CC BY 4.0. Vet prices in `data/vet_prices.csv` cite their sources.

## Photo features (added 2026-12-17)
If a rescuer adds a photo, the app reads it on the device (it is never uploaded): MobileNetV2 turns it into 16 numbers that join
the long-stay model, and a 64-bit photo hash feeds the duplicate-ask check. Under rescuer-grouped 5-fold CV the photo lifts
long-stay AUC from 0.746 to 0.759 (+0.013, 95% CI +0.007 to +0.019; `results/borrow_image_ablation.json`). The browser
reproduces the Python features: median probability gap 0.0000005 on 300 photos (`results/parity_photo_result.json`).
Without a photo the listing-only model is used. Third-party files and credits: `app/THIRD_PARTY.md`.
