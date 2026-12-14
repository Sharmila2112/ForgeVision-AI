# TODO

Ordered by impact on the project's credibility. **manual** = needs the owner.

## Real data
- [ ] **manual** Run `ml/notebooks/kolektorsdd2_segmentation.ipynb` on a Colab T4 (steps in docs/MODEL_TRAINING.md);
      import the bundle; record the metrics in EXPERIMENT_LOG.md; update README "Current status" and docs/PORTFOLIO.md.
- [ ] Upgrade `mvtec_ad_anomaly.ipynb` to the KolektorSDD2 standard (GPU device, early stopping, figures, export bundle).
      **manual**: fill in MVTec's download form yourself.
- [ ] Multi-seed classifier comparison on a real classification dataset with a verified licence.
- [ ] NEU-DET: confirm licence (**manual**) or drop it.

## Product and quality
- [ ] Playwright E2E for upload → result → report (needs Node.js locally or a Playwright container).
- [ ] Calibration analysis (reliability diagram) for classifier confidence.
- [ ] PatchCore-style anomaly baseline for comparison with the autoencoder.
- [ ] Evaluate a pretrained-ViT option (check weights licence first).

## Repository
- [ ] **manual** `git init`, first commit (check .gitignore excludes .env, models, data, dist), create the GitHub repo,
      push, and confirm every CI job passes. Authorise before any push.
