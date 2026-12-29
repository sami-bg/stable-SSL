# Fused pipeline and PlanLoader

`stable-pretraining` owns augmentation, fusion, and the training loader on top of
`stable-datasets` (`sds`). Dependency is one-way: import builders and storage from
`sds`, compile transforms with `stable_pretraining.data.pipeline`, and load batches
with `PlanLoader`.

## Building a pipeline

Use native ops under `stable_pretraining.data.pipeline` (`Compose`, `MultiView`,
`RandomResizedCrop`, `PatchMask`, `UniformTemporalSubsample`, and so on). Call
`compile_pipeline(transforms)` when you need a `CompiledPipeline` and
`fused.storage_spec_inferred` for materialization hints.

External libraries (`torchvision`, `torchaudio`, custom callables) are **not**
rewritten. They run as plain per-sample callables, stop partial decode / GPU fusion
at that point, and raise a single `FusionBreakWarning` (silence with
`warn_fusion_breaks=False`). Ops **before** the break still fuse.

## Loading batches

`sds` exposes decode-only APIs (`decode_loader`, row storage, materialize). For
training with transforms and fusion, use `PlanLoader`:

```python
from stable_pretraining.data.loader import PlanLoader
import stable_pretraining.data.pipeline as T

loader = PlanLoader.from_dataset(
    ds,
    batch_size=64,
    transforms=T.Compose(T.RandomResizedCrop(224), T.Flip(), T.Normalize()),
    shuffle=True,
    device="cuda",
)
```

`PlanLoader(dataset, batch_size, ...)` is equivalent when `dataset` is a
`StableDataset`. `DatasetMixer` builds child loaders the same way. Inspect fusion
with `loader.explain()`; optional `loader.materialize(...)` aligns on-disk storage
with `infer_storage(loader)`.

Optional extras: install with `pip install -e ".[fused-data]"` for obstore, OpenCV,
PyAV, and hypothesis used by loader tests.
