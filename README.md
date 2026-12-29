# Fine-tuning Phi-3.5 with LoRA on synthetic mental health data

[Open the notebook](Mental_Health_Fine_Tuning.ipynb) · [Synthetic dataset](mental_health_dataset.csv)

This experiment converts 10,000 synthetic records into instruction pairs. The task is to reproduce a response format derived from scores. Agreement with these generated targets measures how closely the model follows the labeling rules. It provides no evidence of clinical effectiveness.

```mermaid
flowchart LR
    A[CSV] --> B[80/20 split] --> C[Instruction pairs]
    C --> D[Train LoRA adapters] --> E[Merge and export]
    F[4-bit Phi-3.5 Mini Instruct] --> D
```

## Reproduce the experiment

Use a GPU notebook environment with bitsandbytes support. Update the CSV paths in both the training and inference cells and choose a writable checkpoint directory. Run the data preparation cells first and verify 8,000 training and 2,000 test records. The training configuration uses NF4 quantization and three epochs. The merge step reloads the base model and may need more memory than training.

## Evaluation plan

Compare the base model and adapter on the same held-out prompts with fixed decoding settings. Report exact label agreement, invalid response rate and peak GPU memory. Inspect errors near score thresholds and compare against the deterministic rules that generated the targets before deciding whether inference cost is justified.

Keep the exported weights in an experimental environment. Use synthetic inputs only. This repository does not validate the model for diagnosis or treatment.
