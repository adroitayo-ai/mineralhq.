---
title: MineralHQ
emoji: 🪨
colorFrom: yellow
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# MineralHQ — AI Mineral Identification

This Space runs the MineralHQ React frontend and FastAPI mineral-identification API from one container.

## Required model file

Place the real trained checkpoint at `mineral_resnet18_v2.pth` in this directory. It must be the actual PyTorch checkpoint, not a Git LFS pointer text file. The expected checkpoint keys are `idx_to_label` and `model_state_dict`.

## Endpoints
- `/` — website
- `/health` — application and model status
- `/identify` — POST an image using multipart field name `file`
- `/docs` — API documentation
