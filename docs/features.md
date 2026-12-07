# Frozen feature input

Provide one numeric `.npz` per separately fitted task-encoder fold:

| Arrays | Shape and meaning |
|---|---|
| `fit_y` | Earlier-session integer labels, shape `[n_fit]`. Use contiguous IDs 0--1 or 0--3 in a documented dataset-specific order. All classes must occur in each fit fold. |
| `fit_task`, `query_task` | Frozen task-encoder features from that fold. |
| `fit_original`, `query_original` | Frozen original REVE tokens. |
| `fit_adapted`, `query_adapted` | Frozen adapted REVE tokens, with the same trial order, token order and label mapping as the original checkpoint. |
| `query_y` | Optional later-session labels. Used for reporting accuracy after prediction; never passed to ridge fitting. |
| `query_id` | One unique trial ID per query row. Required for ensembles and must match exactly across folds. Use numeric IDs or fixed-width strings, not object arrays. |

Feature arrays are `[trials, features]` or `[trials, tokens, embedding]`. Non-trial dimensions are flattened in their supplied order. Within each fold, the three branches must use the same ordered trials. Every query row must be a held-out later-session trial under the primary protocol; feature extraction and any task-encoder checkpoint selection must use the paper's early-session protocol. Row IDs can verify order across folds, not the scientific provenance of an input file.

The readout uses population standard deviation with a floor of `1e-4`, unit mean diagonal per branch Gram matrix, the specified convex kernel weights, ridge penalty 1 and an unpenalized class-prior intercept. For ensembles, it averages fold softmax probabilities before taking the argmax. Exported NPZ files contain the three probability matrices in the supplied query order.
