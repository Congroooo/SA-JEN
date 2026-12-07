# SA-JEN: Cross-session EEG motor imagery decoding

SA-JEN combines externally adapted REVE tokens with frozen task features. An energy-normalized ridge readout is fitted on earlier-session trials and applied to later-session trials without recalibration.

![SA-JEN framework](assets/framework.svg)

## Quick start

Use Python 3.10 or later. From the repository root:

```sh
python -m pip install -r requirements.txt
python evaluate.py --demo
python figures/matched_sessions.py
python figures/branch_weight.py
```

The demo compares task-only ridge, joint ridge with original REVE, and joint ridge with adapted REVE using **synthetic features**. The two plots are redrawn from the paper's cohort-level summaries and saved in `rendered/`. No EEG, GPU, checkpoints or internal paths are required for these commands.

For real frozen features, use `python evaluate.py --features fold1.npz fold2.npz --output probabilities.npz`. See the [feature schema](docs/features.md) for array names, class IDs and fold ordering. The default REVE kernel weight is 0.75; set `--reve-weight 0.50` for the equal-weight comparison.

## Formal REVE adapter

`weights/` contains the seed-42, step-5,000 four-source attention LoRA in SafeTensors format. For checksum verification, pinned REVE loading and ordered-token extraction, see [adapter instructions](docs/weights.md).

## Repository map

| Path | Contents |
|---|---|
| `evaluate.py`, `sajen/readout.py` | Runnable single-fold or fold-ensemble readout. Each fold fits scaling, energy and ridge coefficients on its own earlier-session data. |
| `sajen/adaptation.py`, `configs/paper_protocol.json` | Session-risk and reconstruction objective components; reference settings for the four-source adaptation and downstream protocol. PyTorch is needed only if calling the masked-token loss. |
| `figures/`, `data/`, `assets/` | Two figure entry points, aggregate paper results, and editable method SVGs. `Long` in CSV files denotes the ADFCNN-derived task encoder. |

**Scope:** This release loads the formal REVE adapter, runs the feature-level readout and redraws the included aggregate plots. It does not train REVE or the six task encoders from raw EEG. Raw EEG, participant outputs, base and task-encoder weights, training checkpoints and upstream code are not bundled. Use the dataset providers' access conditions and model or code licenses when preparing features. See [release notes](docs/scope.md) for the comparison and provenance details.
