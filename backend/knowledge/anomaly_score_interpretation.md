---
title: Reading anomaly scores
license: CC BY 4.0 (written for ForgeVision AI; not an industry standard)
source: ForgeVision AI project documentation
---

# Reading anomaly scores

## What the score measures

The autoencoder reconstructs an image from a compressed version of itself. Areas
that were not present in the defect-free training images are reconstructed
poorly, so the reconstruction error rises. The score is the average error over
the image. It is a relative measure from one model, not a physical quantity.

## What the threshold means

The threshold is taken from defect-free calibration images, so it reflects how
much error normal surfaces produce. Scores above it are flagged. Changing the
model, the training data or the image conditions changes the score scale, so
thresholds must never be compared across models.

## Limits

A high score shows that something differs from the training examples. It does not
show the size, position or nature of the difference. Pixel maps highlight where the
error is concentrated and should be checked by a person.
