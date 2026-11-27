# Llama 3.1 8B: Customer-Message Triage

A fine-tuned `unsloth/Llama-3.1-8B-Instruct` model that reads customer messages and returns structured triage records. Fine-tuned using LoRA with Unsloth Studio.

**Hugging Face model:** TODO: insert the full adapter repository link (owner/model-name).  
**Export format:** LoRA adapter only.  
**Leaderboard model number:** TODO: insert the selected run number.

## Contents
- [Overview](#overview)
- [Results](#results)
- [Quick start](#quick-start)
- [Dataset](#dataset)
- [Training](#training)
- [Evaluation](#evaluation)
- [Repository structure](#repository-structure)
- [Limitations](#limitations)
- [License](#license)

## Overview

Customer service teams need to identify the type and urgency of incoming messages and determine whether human intervention is required. This project fine-tunes Llama 3.1 8B Instruct to produce a consistent JSON triage record that can support ticket routing and prioritisation. Compared with the untuned baseline, the fine-tuned model achieved higher reported overall, category, urgency, JSON and hard-example scores, although human escalation recall declined.

**Illustrative input**

```text
My parcel has not arrived yet.
```

**Illustrative output (not a recorded model prediction)**

```json
{"category": "delivery", "urgency": "medium", "needs_human": false}
```

The course task defines the following fields:

| Field | Values |
|---|---|
| `category` | delivery, refund_return, product_fault, payment_billing, account_access, general_enquiry |
| `urgency` | low, medium, high |
| `needs_human` | true, false |

## Results

The following scores were reported by the project team. TODO: confirm that both runs used the same held-out examples, prompt and evaluation settings, and record the number of examples and exact metric definitions. The leaderboard's `score` is reported as overall score; confirm whether it corresponds to the course template's “All three correct” metric.

| Metric | Base model | Fine-tuned model | Change (percentage points) |
|---|---:|---:|---:|
| Overall score | 24% | **77%** | +53 |
| Category accuracy | 78% | **90%** | +12 |
| Urgency accuracy | 35% | **93%** | +58 |
| needs_human recall | **95%** | 87% | -8 |
| JSON only / compliance | 76% | **100%** | +24 |
| Hard examples score | 38% | **76%** | +38 |

![Base model against fine-tuned model](assets/comparison.png)

Urgency classification recorded the largest improvement, rising from 35% to 93%. JSON compliance reached 100% on the reported evaluation, and the hard-example score increased from 38% to 76%. Human escalation recall decreased by 8 percentage points; improving escalation detection remains an important priority.

## Quick start

The published model contains a LoRA adapter, not standalone full model weights. A compatible base model and inference environment are required.

### Python with Unsloth

On a compatible NVIDIA GPU environment, clone this repository and install its dependencies:

```bash
git clone https://github.com/salahuddinburhan/Llama-3.1-8B-triage-4-Flatters
cd Llama-3.1-8B-triage-4-Flatters
pip install -r requirements.txt
```

If authentication is required for the adapter or base model, obtain the necessary Hugging Face access and authenticate interactively:

```bash
hf auth login
```

In `serving/inference.py`, set `MODEL_ID` to the actual Hugging Face adapter repository ID (not the base model ID). Then run:

```bash
python serving/inference.py
```

The script uses the original prompt from `data/system_prompt.txt`, a maximum sequence length of 512, 4-bit loading for inference and greedy decoding (`do_sample=False`). Enter a customer message when prompted. The inference quantisation setting is not evidence of the training quantisation method.

### Unsloth Studio

1. Load the published adapter with its compatible base model in the Chat tab.
2. Use the original system prompt in `data/system_prompt.txt` and temperature 0 where supported.
3. Send a customer message and inspect the JSON response.

### Requirements

| Option | Hardware | Tested version |
|---|---|---|
| Unsloth Python | Compatible NVIDIA GPU; VRAM requirement not yet recorded | TODO: record tested versions |
| Unsloth Studio | Compatible GPU environment | TODO: record Studio version |

TODO: independently test the published adapter and these instructions before release. No GGUF, Ollama or vLLM deployment is claimed.

## Dataset

| Split | File | Examples | Source | Languages |
|---|---|---:|---|---|
| Train | TODO: actual filename | TODO | TODO | TODO |
| Evaluation | TODO: actual filename | TODO | TODO | TODO |
| Test (if separate) | TODO: actual filename or remove row | TODO | TODO | TODO |

**Label distribution (training set)**

| Urgency: low | Medium | High | needs_human: true | False |
|---:|---:|---:|---:|---:|
| TODO | TODO | TODO | TODO | TODO |

**Illustrative course data format** (one JSON object per line; verify against the actual files):

```json
{"id": "T001", "message": "...", "category": "delivery", "urgency": "low", "needs_human": false}
```

- **Collection and labelling:** TODO: describe sources, examples contributed by the team and how labels were checked.
- **Cleaning:** TODO: describe actual cleaning, duplicate handling and split-overlap checks.
- **Labelling rules:** TODO: link or describe the actual rules used.
- **Data licence:** TODO: identify permissions and distinguish course-provided data from team-created or third-party data.

## Training

### Method and justification

**Chosen method:** LoRA (Low-Rank Adaptation).

The following is a suggested technical rationale for the team's choice; confirm it against the actual training decision before submission.

| Method | Advantages | Trade-offs | Used? |
|---|---|---|---|
| Full fine-tuning | Updates all model parameters | Higher GPU memory and storage requirements | No |
| LoRA | Trains a small adapter; easier to store and share | Requires a compatible base model | Yes, as reported |
| QLoRA | Reduces base-weight memory during training using quantisation | Quantisation can affect behaviour and compatibility | TODO: confirm training quantisation |

LoRA is appropriate for adapting a pretrained instruction-following model to a narrow classification and structured-output task without updating all base weights. The adapter-only export also reduces the amount of model data that needs to be distributed. The reported evaluation improvements support the usefulness of this adaptation, while reduced human escalation recall indicates that further data and evaluation work may be needed.

**Base model:** `unsloth/Llama-3.1-8B-Instruct`. Its instruction-following design makes it a suitable candidate for structured triage. TODO: confirm the team's actual reasons for selecting it and any hardware, dataset or time constraints.

### Settings

| Setting | Value |
|---|---|
| Base model | `unsloth/Llama-3.1-8B-Instruct` |
| Method | LoRA |
| Quantisation during training | - |
| Tool | Unsloth Studio |
| Tool version | - |
| Epochs | 3 |
| Learning rate | 0.0001 (1e-4) |
| LR scheduler | Cosine |
| Batch size | 2 |
| Gradient accumulation steps | 4 |
| LoRA rank (r) | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| RS-LoRA | Enabled |
| Weight decay | 0.02 |
| Maximum sequence length | 512 |
| Hardware | GPU model: NVIDIA L4 and VRAM : 22GB |
| Training time | 8 minutes 6 seconds |
| Export method | LoRA Only |

See `config/training_settings.json` for the recorded configuration. TODO: reconcile this table with the final configuration and original training settings screenshot.

### Training curves

| Training loss | Evaluation loss |
|---|---|
| ![Training loss](assets/train_loss.png) | ![Evaluation loss](assets/eval_loss.png) |

TODO: ensure both images use the actual filenames and describe the observed loss trends, including any signs of overfitting. No interpretation is provided until the actual curves are reviewed.

### Reproduce

1. Obtain the datasets and original system prompt from `data/`.
2. Use the same preparation scripts and dataset splits as the original run. TODO: specify actual script names and commands.
3. In Unsloth Studio, select the stated base model and configure LoRA with the settings above and the remaining verified parameters.
4. Train for three epochs and select the checkpoint used for the reported leaderboard results. TODO: record the exact run and checkpoint.
5. Export using LoRA Only and evaluate with the original evaluation configuration.

## Evaluation

Use the same held-out examples, system prompt and inference settings for the untuned base model and fine-tuned adapter. The course evaluation script is `scripts/auto_eval.py`.

```bash
python scripts/auto_eval.py --help
```

TODO: replace this help-only command with the actual evaluation commands and document the model backend, dataset path, output paths and metric definitions. Do not include API keys or private server addresses.

The manually recorded score summaries are located in `results/base_model/report.json` and `results/fine_tuned_model/report.json`. TODO: include the original reports and individual predictions generated by the evaluation process, if available, and confirm file paths.

**Error analysis**

| Message | Expected | Predicted | Why |
|---|---|---|---|
| TODO: actual misclassified example | TODO | TODO | TODO: analysis based on the prediction |

The aggregate recall decline warrants reviewing false negatives where the correct `needs_human` label is `true` but the prediction fails to escalate. Individual prediction records are needed to establish the specific failure patterns.

## Repository structure

```text
.
├── README.md
├── LICENSE             # To be added
├── .gitignore
├── requirements.txt
├── assets/             # Training graphs and comparison chart
├── config/             # Training configuration
├── data/               # Datasets and system prompt
├── scripts/            # Preparation and evaluation scripts
├── serving/            # Inference script
└── results/            # Base and fine-tuned evaluation results
```

TODO: confirm the structure and file paths against the final repository.

## Limitations

- Human escalation recall declined from 95% to 87%; some cases requiring human attention may be missed.
- Hard-example performance remains below 100%, with a reported score of 76%.
- Perfect JSON compliance on the reported evaluation does not guarantee valid JSON on unseen inputs.
- Performance beyond the evaluated dataset, including other languages or message distributions, is not established.
- The adapter requires its compatible base model and an appropriate runtime.
- The model should support, not replace, human review of important customer-service decisions.

## License

- **Code:** TODO: choose MIT or Apache 2.0 with the team's agreement and add the `LICENSE` file.
- **Model:** **Built with Llama**, based on `unsloth/Llama-3.1-8B-Instruct` and subject to the [Llama 3.1 Community License](https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/LICENSE) and applicable use policy. Ensure the published model name and notices comply with the base model licence.
- **Data:** TODO: document the applicable data licences and permissions.

## Citation

```bibtex
@misc{llama31_customer_triage_2026,
  author = {TODO: team members},
  title  = {Llama 3.1 8B: Customer-Message Triage},
  year   = {2026},
  url    = {https://github.com/YOUR_USERNAME/YOUR_REPOSITORY}
}
```

## Acknowledgements

Unsloth Studio and the Meta Llama model authors. TODO: acknowledge the instructor, course and data contributors as appropriate.

## Authors

TODO: insert the names and GitHub handles of all team members.

## License

- Code: MIT License.
- Model: Llama 3.1 Community License.
- Data: Class-provided datasets and team-generated data,
  subject to their respective permissions.

Built with Llama.