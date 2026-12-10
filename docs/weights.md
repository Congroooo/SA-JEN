# REVE adaptation weights

The shipped SafeTensors file contains 88 frozen matrices (A and B for the QKV and output projections of each of the 22 layers). It is exported directly from the four-source seed-42, step-5,000 checkpoint. The adjacent JSON records the source checkpoint and exported-file SHA-256, upstream revisions, rank and scaling. The external training classifier, reconstruction head and mask token are not needed to extract ordered tokens and are not bundled.

```sh
python -m pip install -r requirements-weights.txt
python -m sajen.reve_lora
```

The check does not need network access. To extract tokens in Python:

```python
from sajen.reve_lora import load_reve, ordered_tokens

encoder, position_bank = load_reve()
tokens = ordered_tokens(encoder, position_bank, reve_trials, channel_names)
```

Supply `reve_trials` as a tensor of already preprocessed `[trials, channels, 600]` inputs (three seconds at 200 Hz, with the experiment's amplitude scaling already applied). Channel order must match the supplied names. This is not a raw EEG preprocessing routine. The default loader uses the pinned official Hugging Face model and position bank, which execute upstream model code. Review the pinned code before use. For cached upstream files use `load_reve(cache_dir=..., local_files_only=True)`. For the original checkpoint control use `load_reve(adapted=False)`.

The adapter does not contain task-encoder weights, which are still required to produce the other branch for joint ridge.

## License and provenance

The SA-JEN adapter is a modified, unofficial derivative of
[REVE-base at dc2a075](https://huggingface.co/brain-bzh/reve-base/tree/dc2a075c287bb2f6c04ee5875bd79535a0f7dba6).
It is not produced, validated, or endorsed by the REVE authors. It is
distributed under the [REVE Responsible Use License v1.0](../weights/LICENSE-REVE.md),
copied from the pinned upstream revision. REVE was developed by BRAIN
(BRoader Artificial Intelligence), Lab-STICC (CNRS UMR 6285), IMT Atlantique.
The upstream copyright and attribution are preserved in the license.

The four external adaptation sources were [OpenBMI](https://doi.org/10.5524/100542),
[Kumar2024](https://doi.org/10.5281/zenodo.10694880),
[BCI Competition IV 2b](https://www.bbci.de/competition/iv/desc_2b.pdf), and
[PhysioNet EEG Motor Movement/Imagery](https://doi.org/10.13026/C28G6P).
This repository does not redistribute those recordings or the original REVE
weights. Obtain them from their respective providers and follow their terms.
