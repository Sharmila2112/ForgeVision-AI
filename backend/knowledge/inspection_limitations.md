---
title: Limits of automated inspection outputs
license: CC BY 4.0 (written for ForgeVision AI; not an industry standard)
source: ForgeVision AI project documentation
---

# Limits of automated inspection outputs

## Training data sets the boundary

A model can only recognise patterns that resemble its training data. Defects that
are rare, new, or visually unlike the training examples can be missed. Lighting,
camera angle and surface finish that differ from training conditions can change
results.

## Explanations are not proof

Heatmaps show where a model's internal signal was strongest. They help a reviewer
look at the right area, but a heatmap is not a measurement and does not confirm a defect.

## Language summaries

Automatically written text restates model outputs and reference notes. It can be
wrong. Every number and citation in a report should be checked against the stored
record before it is used for a decision.
