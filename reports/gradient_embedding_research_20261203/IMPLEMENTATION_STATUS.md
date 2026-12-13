# Exp15–18 implementation status

Implemented in [src/exp/exp15_18_support_optimization](../../src/exp/exp15_18_support_optimization/README.md).

- Exp15: five large spatial crops with rotating photo assignment.
- Exp16: image-domain and epsilon-domain intersection projection.
- Exp18: mild brightness schedule only.
- Exp17: independent clean feature-geometry audit; no automatic metric loss or attack release.

All three attack arms retain original global/OSRT losses, target crop, fusion, controller, beta1, alpha1, epsilon16, singleton caption bank and five gradient views. Historical source hashes remain unchanged. Correct sampler seed2023 and runtime metadata are recorded. Original evaluation adapter bytes and fixed reference/baseline cache identities are preserved.

Verification: 13 CPU tests passed, including actual frozen E1 runner parity using arithmetic features, all three arm support/domain contracts, strict verifier rejecting corrupted crop geometry, queue/evaluation identity and seven geometry/calibration checks. Python compileall passed. No pretrained model was loaded locally.

Code-only bundle: `C:/Users/Mario/Documents/ResearchReports/osrt_exp15_18_20261203/osrt_exp15_18_code.zip`.
23 files, 87,182 bytes. ZIP CRC, every manifest member SHA and equality with current source files independently verified.

Bundle SHA256: `0ffdb4b2f47a429bbd08106c3b6af6e37db88d37876b1cf9b774dff758fa189b`.
Manifest SHA256: `c1eec14712ec46d0881ec6d3af54c64b542bf9f6bddfdb7fe5b42328270dea31`.

MoLab deployment and GPU smoke have not been performed. The pipeline is configured to require eight smoke checkpoint readbacks before the60-pair production queue, then caption/evaluation on the three original VLMs. Effectiveness and GPU runtime remain unmeasured. Exp17 additionally needs a valid independent calibration manifest, at least32 fit plus32 validation images/captions, excluding benchmark RGBs.
