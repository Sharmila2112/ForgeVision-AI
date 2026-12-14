---
title: Surface finding triage notes
license: CC BY 4.0 (written for ForgeVision AI; not an industry standard)
source: ForgeVision AI project documentation
---

# Surface finding triage notes

## Overview

These notes describe how a person reviewing an automated surface inspection
might triage a finding. They are general working notes written for this
project. They are not a quality standard and must be replaced by the procedures
of the organisation that uses the system.

## Classifier output

A classifier names the most likely category of the image. Treat the category as
a prompt for visual review, not as a confirmed diagnosis. Low confidence means
the model is unsure and a visual check matters more.

## Anomaly review

An anomaly model compares a surface with patterns learned from defect-free
examples. A flagged image means the surface looks unlike the training examples.
It does not say what kind of defect is present, and an unflagged image does not
prove the surface is free of defects.

## Escalation

Escalate to a qualified inspector when the classifier and anomaly model disagree,
when a flagged image shows a defect type the classifier does not know, or when
the image quality is poor. Record the decision and the reason in the inspection record.
