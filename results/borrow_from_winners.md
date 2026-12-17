# What to borrow from the PetFinder Adoption Prediction (2019) and Pawpularity (2021) top solutions
Date 2026-12-17. All tests: long-stay target, 5-fold GroupKFold by RescuerID, same GBM, paired rescuer bootstrap (500) for the AUC change.
Sources (ideas only, no code copied): 2019 2nd place (later 1st after the DQ) summary by u++ (discussion/88773), k_features by kaerururu (88812), g_features by gege (88963), code post by takuoko (102099); Pawpularity 1st place by Giba (discussion 301686).

| Idea from winners | Test here | Result | Verdict |
|---|---|---|---|
| First-photo CNN embedding (2019: DenseNet121 on first image; Pawpularity: pretrained ImageNet features) | MobileNetV2 (runs in browser via TF.js) 1280-d pooled embedding, PCA 16 fit inside each training fold | AUC 0.7459 -> 0.7602, change +0.014 (95% CI +0.008 to +0.021); photo coverage 97.7% | TAKE (biggest gain) |
| ImageNet 1000-class head features (Pawpularity winner found them best) | PCA 32 of MobileNetV2 class probabilities | +0.001 (-0.003 to +0.006) | SKIP (pooled embedding is better for this target) |
| Duplicate photo post-processing (2019 team, based on appian's kernel) | 64-bit dHash of first photo; compare with CareGap's text duplicate check | 97 exact photo-duplicate pairs; text check misses 52, incl. 28 of 35 pairs across different rescuer accounts (same animal, different name and text) | TAKE as a safeguard |
| Google Vision metadata (labels, crop, colour) | First-photo summary features | +0.005 (+0.001 to +0.009) | SKIP: paid API; the free in-browser photo model beats it |
| Google NL sentiment of description | doc score, magnitude, counts | +0.004 (-0.001 to +0.008) | SKIP: not significant, paid API |
| TF-IDF -> SVD of description | 16 dims, fit inside folds | -0.001 (-0.008 to +0.006) | SKIP |
| RescuerID frequency / aggregations | not run | Banned: counts over all listings use later listings (BAN-19) | SKIP |
| Adversarial validation to drop 15% of train | not run | Leaderboard trick for train/test shift | SKIP |
| OptimizedRounder, rank averaging for QWK | not run | Our target is binary AUC | SKIP |
| Pawpularity large Swin/BEiT ensembles, SVR stacks | not run | V100-scale, not browser; Pawpularity has no adoption outcome to validate against | SKIP |
| Population/area by state (external) | not run | State already a feature | SKIP |
| 2019 1st place (bestpetting) | not run | Disqualified: hidden scraped test data (RES-02) | NEVER |
