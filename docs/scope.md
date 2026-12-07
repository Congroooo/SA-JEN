# Release scope and provenance

- The public readout is a dependency-light implementation of the frozen feature-level solver used in the experiments. The formal reference is the mean-diagonal-normalized weighted kernel solve; the identical query score is evaluated with primal block coefficients.
- The full comparison conditions include released REVE, the four-source adapted checkpoint, and six independently trained task encoders. The paper's pooled set of backbone comparisons is not a single combined model. The 75% shared weight is the setting used in the sensitivity sweep and the corresponding main comparison; 50:50 is the equal-weight reference.
- `matched_session_effects.csv` contains participant-bootstrap **summaries**, not participant data. With the same late-session queries, gap reduction is the cross-session gain minus the within-session gain. Later-session support is a diagnostic and does not enter the primary fitting procedure.
- `branch_weight_sweep.csv` is the fixed cohort-by-backbone sweep. The other CSV tables are stored as published-comparison inputs, not outputs of the synthetic demo.
- Adaptation helpers expose the session-risk update and masked reconstruction loss. The full waveform, tokenizer/mask construction, warmup and LoRA training pipeline is not bundled.
- Method diagrams are editable SVGs derived from the SA-JEN design. Codex assisted with SVG authoring. Waveform shapes in these diagrams are schematic.

This is a local publication candidate. Add the approved license, citation metadata and any approved artifact links before uploading. No publication or permission to redistribute third-party assets is implied.
