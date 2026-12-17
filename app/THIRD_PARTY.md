# Third-party components in app/

| File | What | Source | Licence |
|---|---|---|---|
| vendor/ort.wasm.min.js, vendor/ort-wasm-simd-threaded.mjs, vendor/ort-wasm-simd-threaded.wasm | ONNX Runtime Web 1.20.1 (WebAssembly backend) | npm package onnxruntime-web, Microsoft | MIT |
| photo/mnv2_emb.onnx | MobileNetV2 with ImageNet weights (no classifier head, average pooled), converted from Keras Applications with tf2onnx | Keras Applications (Sandler et al., 2018) | Apache 2.0 |

Ideas credited (no code copied): first-photo CNN features and duplicate-image detection from the 2019 PetFinder.my Adoption
Prediction 2nd-place team (Kaggle discussions 88773, 88812); pretrained ImageNet image features from the 2021 Pawpularity
1st-place solution (Kaggle discussion 301686).
