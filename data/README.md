# SA-JEN result data dictionary

These are aggregate estimates and confidence limits from the paper experiments,
not from the synthetic demo. The release does not contain raw EEG, trial
predictions or participant-level arrays. Long is the ADFCNN-derived encoder.
The cohorts contain 9 BCIC2A, 15 MI4 and 10 Pan2025 participants. The added
comparisons use seed 42; the main multiseed experiments are separate.

- ACC, balanced ACC and macro-F1 columns denote percent when suffixed with
  pct. Differences and their bounds are in percentage points (pp). Some
  exports use bare names for percent scores, as listed below.
- reve_weight_pct is the share of REVE in integer percent. reve_weight in the
  external-supervision export is a fraction. A higher REVE share is not a
  larger fraction of the learned coefficients.
- Intervals are saved paired participant-bootstrap 95% percentile bounds,
  not recomputed from aggregate endpoints. Cohort rows average the six
  encoder means. For the component controls with intervals, averaging across
  encoders precedes participant resampling.
- Matched-query gaps are within-session ACC minus cross-session ACC, on the
  same late-session queries. Positive gap reduction means a smaller gap.

## Original CSVs (unchanged)

| File | Contents |
| --- | --- |
| branch_weight_sweep.csv | Encoder/cohort sweep; literal weight percentages and ACC/BACC/macro-F1 |
| component_ablations.csv | Earlier component summary; retains its original scope |
| cross_backbone_results.csv | Original vs. adapted REVE, by encoder and cohort |
| finetuning_controls.csv | Earlier standalone and joint fine-tuning summaries |
| main_weight_robustness.csv | Main contrasts and paired intervals at 50% and 75% |
| matched_session_effects.csv | Adapted vs. original REVE on matched queries, not joint vs. fusion |

## Added CSVs

| File | Fields and relationship to paper |
| --- | --- |
| branch_ablation75.csv | Table 3: task_only, adapted_reve_only and joint are ACC in percent; vs_task and vs_reve are joint minus the respective single branch, with bounds. |
| cross_encoder_component_ablations.csv | Sealed aggregate Global, Pooled, DROOff and MaskOff contrasts at both weights. Includes the REVE trace share before branch normalization. |
| external_supervised_lora.csv | Same four-source inputs and step budget, classification-only adaptation. original_acc, supervised_acc and full_acc are percent. Contrast columns are method A minus method B as named. Distinct from downstream LoRA. |
| component_table_values.csv | Table 4 / S14 / S15 materialization of the joint sealed evaluation of component and supervised-LoRA controls. Dataset, encoder, REVE share and control identify each row. full_minus_control_pp and its CI are the paired effect; Mean is the paired cohort roll-up. |
| full_session_readout_comparison.csv | Table 5 source, both weights. joint_minus_fusion_pp is joint minus score_average or separable, depending on the fusion field. The table uses 75%. |
| matched_readout_comparison.csv | Matched-query factorial contrasts and CI bounds; the tables select ACC and fusion_vs_joint_adapted. same/cross changes are fusion minus joint; gap reduction is joint gap minus fusion gap. |
| matched_readout_endpoints75.csv | Table 6 / S8 absolute ACC in percent: early support (cross), disjoint late support (within), each under joint and score fusion. Flattened from the sealed matched factorial results. |
| downstream_lora_ifnet.csv | Table S11: matched IFNet V2 comparisons at 50% and 75%, with original, early-session LoRA and external-adaptation endpoints in percent and signed differences in pp. |
| downstream_lora_additional_encoders.csv | Tables S12 / S13: the same contrasts for EEGNet, FBCNet, TCFormer and EEG Conformer; external_minus_lora_pp is the Figure 5 point estimate. |
| downstream_lora_adfcnn_contrasts.csv | ADFCNN-derived controls. Figure 5 uses joint_75, Adapted minus Original FT60. |
| later_session_adaptation_effects.csv | Figure S1 means and bounds: adapted minus original, same joint-ridge fit protocol at 75%. |
| class_confusion_shifts.csv | Figure 6 inputs, averaged over participant-level row-normalized confusion differences. Rows specify cohort, true class, predicted class, participant count and adapted-minus-original pp. |

## Reproduction

From the package root:

    python figures/paper_controls.py
    python figures/matched_sessions.py
    python figures/branch_weight.py

The control script generates ten numeric tables (3--6, S8, S11--S15),
Figure 5, Figure 6 and Figure S1. Its PDF/SVG panels convey the same values
but are not pixel-identical to the manuscript. Its table CSVs reproduce the
printed numbers, not LaTeX typography or boldface. The other two commands
regenerate the Figure 4 and Figure 7 visualizations from existing CSVs.
The S2 participant plot and S3/S4 individual visualization panels are not
reproducible from these aggregate inputs. The code does not refit models or
regenerate bootstrap distributions.
