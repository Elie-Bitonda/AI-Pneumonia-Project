# Experimental decisions at implementation checkpoint 1

I separate implemented infrastructure from unexecuted experimental hypotheses.

| Baseline or approved plan | Checkpoint evidence | Implemented decision | Reason and impact |
|---|---|---|---|
| Preserve existing cohort and partitions | The saved canonical, grouping, constraint and assignment tables are available | Pin their exact SHA-256 bytes and consume saved assignments | No canonicalization, component or fold regeneration; baseline remains authoritative |
| Investigate padding geometry | The baseline provides exact G1/A1 operations | Add G2/G3 in a new module; retain exact G1/A1 parity | Stretching/cropping are experimental alternatives, not established improvements |
| CLAHE comparison | OpenCV is absent locally | Implement lazy C2 backend with fixed 2.0/(8,8), before geometry | Real-backend validation is deferred rather than fabricated |
| Expanded mild augmentation | Pillow/NumPy are available | Add explicitly seeded A2 and provenance masks | Only training receives stochastic transforms; interpolation-boundary mask limitation is documented |
| Internal-validation selection only | Saved role tables support direct isolation checks | Reject other metric roles in selection; keep outer inference and XAI unconditionally locked | No candidate outer inference and no benchmark-derived outer unlock |
| Architecture exact ties | The protocol prioritizes DenseNet-121 | Freeze DenseNet-121, EfficientNet-B0, ConvNeXt-Tiny order | This order is prespecified rather than based on observed results |
| XAI as shortcut-risk evidence | No objective shortcut-failure criterion was approved | Keep XAI outside selection and record criterion as null | No improvised visual criterion or post-hoc threshold |
| 45 fits as a core upper bound | No training has been executed | Expose no full-grid CLI; provide one-epoch benchmark entry point behind explicit authorization | Benchmark remains unexecuted and cannot expose outer metrics |
| Preserve dependencies | Python 3.12.14; torch, torchvision, cv2 and grad-cam absent | Propose dependencies separately without installation | Existing requirements and scientific environment remain unchanged |
| NumPy compatibility | Public metadata for OpenCV 4.12 requires NumPy <2.3; baseline pins 2.5.3 | Propose OpenCV 4.11.0.86 for later compatibility checks | Metadata feasibility does not establish binary compatibility |
| Headless OpenCV with XAI | grad-cam 1.5.5 requires opencv-python | Propose one normal OpenCV variant for combined CLAHE/XAI; keep headless as a mutually exclusive alternative | Avoid two packages providing the same cv2 namespace; no dependency bypass |
| Training decisions require justification | No optimizer, batch or fine-tuning experiment has occurred | Leave protocol training decisions null and require explicit benchmark arguments | Proposed values are reviewable without being silently frozen |

The original Phase 1 and Phase 2 decision records, notebooks, reports and
processed evidence are not edited by this extension. Numerical experimental
results will be recorded only after authorized execution produces them.
