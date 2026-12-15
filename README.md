<!-- status-badge:start -->
[![Status: Maintained](https://img.shields.io/badge/status-Maintained-blue)](#current-status-dec-14-2026) [![ci.yml](https://github.com/eyeoverthink/moe-router-micro/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/eyeoverthink/moe-router-micro/actions/workflows/ci.yml)
<!-- status-badge:end -->

# MoE Router Micro (`v1.0.0`)

**Zero-dependency Sparse Top-2 Mixture-of-Experts (`8 x [8->16->8]`) trainer for Node.js & browsers with joint end-to-end SGD across gate + active experts, Switch-style `AuxLoss` gradients, and central finite-difference gradient verification.**

<!-- status-2026-12-14:start -->
## Current status (Dec 14, 2026)

- **What it is:** A zero-dependency sparse Top-2 mixture-of-experts router trainer for Node.js and browsers (v1.0.0).
- **Live / maintained:** Live and maintained: https://eyeoverthink.github.io/moe-router-micro/
- **Just merged:** #1, README section on setting up GitHub Pages deployment.
- **Open PRs pending:** None.
<!-- status-2026-12-14:end -->

- **Live Browser Trainer & Simulator:** https://eyeoverthink.github.io/moe-router-micro/

## Improvements Over Original `Real-Moe-Router-Trained.html` (`GREEN` Extraction)

1. **Joint End-to-End Expert + Gate Backprop:** Propagates cross-entropy gradients through the renormalized Top-2 gate Jacobian into `W_g, b_g` AND into active experts `W1, b1, W2, b2` (no longer frozen).
2. **Wired Differentiable `AuxLoss`:** Computes Switch-Transformer load-balancing loss $L_{aux} = \lambda \cdot E \sum_i f_i P_i$ and backpropagates $\frac{\partial L_{aux}}{\partial z}$ through the softmax Jacobian into router weights.
3. **Standard He / Xavier Initialization & Clean Formulas:** Fixes formula notation ($y = \sum_{i \in TopK} \tilde{G}(x)_i E_i(x)$ separate from total scalar loss $L = L_{CE} + \lambda L_{aux}$), fixes off-by-one step counter, and removes stale footer metrics.
4. **Central Finite-Difference Verification:** Built-in `verifyGradients()` test suite verifies analytical vs numeric gradients to `< 1e-6`.

## Quick Start

```bash
npm test
```

## GitHub Pages deployment

Before the first deployment, enable GitHub Pages in the repository's **Settings → Pages**
and select **GitHub Actions** as the build and deployment source. The Pages workflow
deploys `docs/` when it or the workflow changes on `main`. If a deployment fails
because Pages was not configured, configure it and run **Deploy GitHub Pages**
manually from the **Actions** tab.
