# Streaming Fraud R&D Sandbox

This repository explores how artificial streaming activity can be detected in a large-scale music streaming platform when adversarial behavior evolves over time.

Because real streaming fraud data is highly sensitive and proprietary, the project uses synthetic event-level data to simulate realistic user behavior, inject multiple fraud strategies, and evaluate how detection quality changes as fraud adapts.

The focus is not on maximizing model accuracy, but on understanding trade-offs, failure modes, and system-level behavior.

---

## Problem

Artificial streaming activity undermines recommendation quality, artist payouts, and platform trust.

Fraud is rarely static:
- attackers coordinate across accounts
- behavior shifts in response to detection
- labels are delayed or incomplete

This project models fraud as an evolving system rather than a single classification task.

---

## Simulated Streaming Environment

The synthetic environment includes:
- users with heterogeneous listening intensity
- tracks with long-tail popularity
- session-level streaming events with timestamps, devices, IP clusters, and completion ratios

Events are generated daily over multiple weeks to enable temporal analysis.

---

## Fraud Strategies Modeled

Three adversarial strategies are injected:

**1. Account farms**
- bursts of high-volume streaming
- tightly shared IP clusters
- near-perfect completion rates
- gradually rate-limited over time

**2. Coordinated streaming rings**
- groups of users boosting a small set of target tracks
- strong temporal alignment
- increasing device and IP diversity as detection pressure increases

**3. Slow-burn mimicry**
- low-volume behavior designed to resemble legitimate users
- mixed organic and target tracks
- high variance in completion and device usage

Fraud behavior becomes progressively more stealthy over time to simulate adaptation.

---

## Feature Engineering

Daily user-level features include:
- stream volume and repetition ratios
- IP and device diversity
- completion statistics
- streams per IP

These features are designed to be interpretable and comparable across detection approaches.

---

## Detection Approach

Two complementary detection layers are used:

**Rule-based signals**
- high repetition ratios
- unusually high streams per IP
- near-perfect completion with limited track diversity

**Unsupervised anomaly detection**
- Isolation Forest trained on daily user aggregates

Flags are combined for ranking and evaluation.

---

## Evaluation & Drift

Detection quality is evaluated daily using weak user-level labels (for offline analysis only).

The plot below shows how precision and recall change over time as fraud strategies adapt:

![Detection drift over time](outputs/figures/precision_recall_over_time.png)

Early fraud is easier to detect, while later adaptations reduce recall and shift precision, illustrating the need for continuous monitoring and iteration.

---

## Key Takeaways

- Fraud detection is a dynamic system, not a static model
- Simple interpretable signals remain valuable under distribution shift
- Monitoring detection quality over time is as important as model choice

---

## Next Steps

Potential extensions:
- graph-based features (user–IP–track networks)
- delayed label simulation and weak supervision
- retraining cadence experiments
- human review prioritization strategies

---

## Disclaimer

This project uses entirely synthetic data and is not affiliated with or representative of any real streaming platform.
