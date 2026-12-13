---
title: P-A Paul Guillaume × Ambroise Vollard
emoji: 🖼️
colorFrom: indigo
colorTo: pink
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: apache-2.0
---

# 🖼️ P-A: Paul Guillaume × Ambroise Vollard

> An art authenticity verification chatbot where two virtual art appraisers judge at the same time

## Overview

Paul Guillaume and Ambroise Vollard were legendary art dealers and appraisers active in early
20th-century Paris. This service borrows their names, **ensembling** two independent image
classification models to provide a preliminary judgment of an artwork's authenticity.

- ✅ **Both appraisers judge it genuine** → "Wow!"
- ⚠️ **Even one suspects it's fake** → "This may be a fake, please consider it carefully"

## Models Used

| Appraiser | Model | License |
|---|---|---|
| 🎩 Paul Guillaume | [`prithivMLmods/Deep-Fake-Detector-v2-Model`](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model) | Apache 2.0 |
| 🎨 Ambroise Vollard | [`umm-maybe/AI-image-detector`](https://huggingface.co/umm-maybe/AI-image-detector) | Public |

## Running Locally

```bash
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:7860 in your browser.

## Deploying to Hugging Face Spaces

Connecting this repository as-is to [HF Spaces](https://huggingface.co/spaces) will deploy it automatically.

1. Create a new Space at https://huggingface.co/new-space (SDK: Gradio)
2. Under `Repository`, connect this GitHub repo or upload the files directly
3. It will be usable after the automatic build

## Limitations

This service is a **reference-only preliminary judgment tool** that uses general-purpose
AI-generated image / deepfake detection models. For precise art appraisal, please
always consult a professional appraisal institution.

## License

Apache License 2.0
