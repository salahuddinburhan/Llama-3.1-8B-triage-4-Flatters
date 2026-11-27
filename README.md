# Llama 3.1 8B: Customer-Message Triage

A fine-tuned `unsloth/Llama-3.1-8B-Instruct` model that classifies customer messages and returns structured triage records. Developed by **Team 4-Flatters** using LoRA and Unsloth Studio.

**Hugging Face adapter:** [salahuddinburhan/Llama-3.1-8B-triage-4-Flatters](https://huggingface.co/salahuddinburhan/Llama-3.1-8B-triage-4-Flatters)
**Export format:** LoRA adapter only.  
**Leaderboard model number:** 4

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


Customer service teams need to identify the type and urgency
of incoming messages and determine whether human intervention
is required. This project fine-tunes Llama 3.1 8B Instruct
to produce consistent JSON records that support ticket
routing and prioritisation.

Compared with the untuned baseline, the fine-tuned model
demonstrates improvements across all six evaluation metrics,
increasing its overall score from 44% to 77%.

**Illustrative input**

```text
My parcel has not arrived yet.
```

**Illustrative output (not a recorded prediction)**

```json
{"category": "delivery", "urgency": "medium", "needs_human": false}
```

| Field | Allowed values |
|---|---|
| `category` | delivery, refund_return, product_fault, payment_billing, account_access, general_enquiry |
| `urgency` | low, medium, high |
| `needs_human` | true, false |

## Results

The following percentages are the evaluation scores reported by the team. The exact leaderboard metric definitions and whether both runs used identical evaluation conditions have not been independently verified.


| Metric | Base model | Fine-tuned model | Change (pp) |
|---|---:|---:|---:|
| Overall score | 44% | **77%** | +33 |
| Category accuracy | 81% | **90%** | +9 |
| Urgency accuracy | 75% | **93%** | +18 |
| Needs human recall | 42% | **87%** | +45 |
| JSON compliance | 98% | **100%** | +2 |
| Hard examples score | 50% | **76%** | +26 |


![Base model against fine-tuned model](assets/comparison.png)


Human escalation recall showed the largest improvement,
increasing from 42% to 87%, followed by the overall score,
which improved from 44% to 77%.

Urgency accuracy increased from 75% to 93%, while category
accuracy improved from 81% to 90%. JSON compliance reached
100%, and performance on hard examples increased from
50% to 76%.

The fine-tuned model demonstrates improvements across all
six reported evaluation metrics.

## Quick start

The published model is a LoRA adapter, not standalone full model weights. A compatible base model and inference environment are required.

### Python with Unsloth

On a compatible NVIDIA GPU environment:

```bash
git clone https://github.com/salahuddinburhan/Llama-3.1-8B-triage-4-Flatters.git
cd Llama-3.1-8B-triage-4-Flatters
pip install -r requirements.txt
```

If authentication is required for the adapter or base model, obtain the necessary access and authenticate interactively:

```bash
hf auth login
```

Check that `MODEL_ID` in [`serving/inference.py`](serving/inference.py) points to the final Hugging Face adapter repository, then run:

```bash
python serving/inference.py
```

Enter a customer message when prompted. The script uses [`data/system_prompt.txt`](data/system_prompt.txt), a maximum sequence length of 512, 4-bit loading for inference and greedy decoding (`do_sample=False`). Inference quantisation does not establish the precision used during training.

### Unsloth Studio

1. Load the published adapter with its compatible base model in the Chat tab.
2. Use the original system prompt and temperature 0 where supported.
3. Send a customer message and inspect the JSON response.

### Requirements

| Component | Specification |
|---|---|
| Base Model | Llama 3.1 8B Instruct |
| Training Platform | Unsloth Studio |
| Training GPU | NVIDIA L4 |
| Available VRAM | 22 GB (reported) |
| Training Method | LoRA |
| Model Format | LoRA Adapter |
| Inference Framework | Unsloth Python / Unsloth Studio |
| Inference Quantisation | 4-bit |
| Maximum Sequence Length | 512 tokens |

Python dependencies are provided in `requirements.txt`.

Minimum inference hardware requirements and exact software
versions have not been independently verified.

## Dataset

The dataset consists of customer-service messages designed for structured classification by category, urgency and whether human intervention is required.

| Split | File | Examples |
|---|---|---:|
| Training | [`data/train.jsonl`](data/train.jsonl) | 667 |
| Testing (questions only) | [`data/triage_test_100_questions.jsonl`](data/triage_test_100_questions.jsonl) | 100 |

A separate validation split, language breakdown and the number of team-contributed versus course-provided examples have not been documented.

### Category distribution

| Category | Examples |
|---|---:|
| Delivery | 119 |
| Product fault | 113 |
| Refund / return | 112 |
| Payment / billing | 110 |
| General enquiry | 107 |
| Account access | 106 |
| **Total** | **667** |

### Urgency distribution

| Urgency | Examples |
|---|---:|
| Low | 202 |
| Medium | 288 |
| High | 177 |
| **Total** | **667** |

### Human escalation distribution

| Needs human | Examples |
|---|---:|
| True | 252 |
| False | 415 |
| **Total** | **667** |

### Data format

The training dataset uses conversational JSONL with system, user and assistant messages. Each assistant response contains a JSON object with `category`, `urgency` and `needs_human`.

### Data quality

- All 667 training records contain parseable JSON answers.
- No exact duplicate training messages were detected after normalising case and whitespace.
- No exact train-test message overlap was detected using the same normalisation.
- The system prompt is consistent across all training records.
- Semantic similarity between examples was not assessed.

### Data sources and licensing

The project uses course-provided datasets and team-generated data, subject to their respective usage permissions. The exact source contributions and labelling review procedure remain undocumented. Third-party data must not be redistributed without permission.

### Dataset limitations

The supplied test dataset contains customer messages but not ground-truth answer labels. Independent reproduction of the reported evaluation requires access to the corresponding labelled test dataset.

## Training

### Method and justification

**Chosen method:** LoRA (Low-Rank Adaptation), as confirmed by the team for its final model.

| Method | Advantages | Trade-offs | Used for final model? |
|---|---|---|---|
| Full fine-tuning | Updates all model parameters | Higher GPU memory and storage requirements | No |
| LoRA | Trains a small adapter; easier to store and share | Requires a compatible base model | Yes |
| QLoRA | Reduces base-weight memory during training through quantisation | Quantisation can affect behaviour and compatibility | No, according to the team's method confirmation |

LoRA is suitable for adapting a pretrained instruction-following model to a narrow classification and structured-output task without updating all base weights. The adapter-only export reduces the amount of model data that needs to be distributed. Llama 3.1 8B Instruct's instruction-following design makes it a suitable candidate for structured triage. These are technical justifications; the team's specific selection constraints have not been recorded.

### Settings

| Setting | Value |
|---|---|
| Base model | `unsloth/Llama-3.1-8B-Instruct` |
| Method | LoRA |
| Training quantisation | Not recorded |
| Tool | Unsloth Studio |
| Tool version | Not recorded |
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
| Hardware | NVIDIA L4; reported VRAM 22 GB |
| Training time | 8 minutes 6 seconds |
| Export method | LoRA Only |

See [`config/training_settings.json`](config/training_settings.json) for the recorded configuration. The values above are team-reported; final-run evidence should be checked against them.



### Training curves

| Training Loss | Evaluation Loss |
|---|---|
| ![Training loss](assets/train_loss.png) | ![Evaluation loss](assets/eval_loss.jpeg) |

| Gradient Norm | Learning Rate |
|---|---|
| ![Gradient norm](assets/gradient_norm.png) | ![Learning rate](assets/learning_rate.png) |

The recorded training loss decreases rapidly during
the early training stages and gradually stabilises
near zero, with an average loss of 0.0228.

The gradient norm decreases and becomes more stable
during the later stages of training.

The learning rate follows a cosine decay schedule,
gradually decreasing towards zero.

The evaluation loss shows an overall decrease with
some fluctuations.

The available evaluation and training graphs have
different recorded step counts. Their association
with the final published checkpoint requires
verification.




### Reproduce

1. Obtain the published `data/train.jsonl` containing
   all 667 training examples and the original system prompt.

2. The `scripts/prepare_data.py` script prepares 207 examples
   from `data/train_raw.jsonl` and `data/data_starter.csv`.
   It represents the initial data preparation process,
   not the complete final training dataset.

3. In Unsloth Studio, select
   `unsloth/Llama-3.1-8B-Instruct` as the base model.

4. Upload the final `data/train.jsonl` dataset and configure
   LoRA using the documented training settings.

5. Train for three epochs and select the intended checkpoint.

6. Export the trained model using LoRA Only.

7. Evaluate the base and fine-tuned models using the same
   labelled test dataset and inference settings.


## Evaluation

The model was evaluated on a customer-message triage task, comparing the original Llama 3.1 8B Instruct model with the LoRA fine-tuned adapter. See [Results](#results) for the reported metrics and comparison chart.

### Evaluation metrics

| Metric | Interpretation |
|---|---|
| Overall score | Reported leaderboard score; verify whether it is the exact-match rate for all three fields |
| Category accuracy | Proportion of correctly classified categories |
| Urgency accuracy | Proportion of correctly predicted urgency levels |
| Needs human recall | Proportion of cases requiring human intervention that are correctly identified |
| JSON compliance | Proportion of responses meeting the JSON-only requirement |
| Hard examples | Reported score on challenging cases |

### Evaluation procedure

The supplied [`scripts/auto_eval.py`](scripts/auto_eval.py) supports Ollama or an OpenAI-compatible API endpoint. It sends test messages to the model with a system prompt, collects responses and scores them against expected labels using `score.py`. It uses temperature 0 for generation. Inspect the supported options with:

```bash
python scripts/auto_eval.py --help
```

The following is an example command template for a compatible endpoint, not a record of the original evaluation command. It requires a separately obtained labelled test dataset and a running model endpoint:

```bash
python scripts/auto_eval.py --test /path/to/labelled_test.jsonl \
  --openai-url http://localhost:8000/v1 --model YOUR_SERVED_MODEL \
  --system data/system_prompt.txt --out results/reproduction
```

Evaluate the base and fine-tuned models separately with the same labelled dataset, prompt and comparable inference settings. Do not publish credentials or private server addresses. The original evaluation command has not been recorded.

The manually recorded score summaries are available in:

- [`results/base_model/report.json`](results/base_model/report.json)
- [`results/fine_tuned_model/report.json`](results/fine_tuned_model/report.json)


### Error analysis

The fine-tuned model demonstrates improvements across
all six evaluation metrics compared with the base model.

Human escalation recall recorded the largest improvement,
increasing from 42% to 87%. However, the model may still
miss cases that require human intervention.

Further improvements can focus on:

- Increasing the diversity of human escalation examples.
- Improving classification of ambiguous customer messages.
- Expanding difficult and complex training examples.
- Reviewing false negatives and incorrect predictions.

Individual prediction records are required for detailed
case-level error analysis.


### Evaluation limitations

The published test questions do not contain ground-truth answers. Original individual predictions are needed for case-level error analysis and the labelled test dataset is required for independent scoring. No specific misclassified example is claimed without those records. The reported results apply to the original evaluation dataset only.


### Published Model Inference Testing

The published Hugging Face adapter was downloaded and
loaded into Unsloth Studio for inference testing.

The model was tested using the original system prompt
and customer messages covering the supported categories.

The inference tests verified the model's ability to
generate structured JSON responses.

Testing evidence is available in the
[assets/inference](assets/inference/) directory.


## Repository structure

```text
.
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── assets/             # Training graphs, comparison chart and inference testing
├── config/             # Training configuration
├── data/               # Datasets and system prompt
├── scripts/            # Preparation and evaluation scripts
├── serving/            # Inference script
└── results/            # Base and fine-tuned evaluation results
```

## Limitations

- Although human escalation recall improved from 42% to 87%, some cases requiring human intervention may still
  be missed.
- Hard-example performance remains below 100%, with a reported score of 76%.
- Perfect JSON compliance on the reported evaluation does not guarantee valid JSON on unseen inputs.
- Performance beyond the evaluated dataset, including other languages or message distributions, is not established.
- The adapter requires its compatible base model and an appropriate runtime.
- The model should support, not replace, human review of important customer-service decisions.

## License

- **Code:** [MIT License](LICENSE).
- **Model:** Subject to the [Llama 3.1 Community License](https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/LICENSE) and applicable use policy.
- **Data:** Class-provided datasets and team-generated data, subject to their respective permissions; the code licence does not automatically apply to all data.

**Built with Llama.**

## Citation

```bibtex
@misc{llama31_customer_triage_2026,
  author = {{Team 4-Flatters}},
  title  = {Llama 3.1 8B: Customer-Message Triage},
  year   = {2026},
  url    = {https://github.com/salahuddinburhan/Llama-3.1-8B-triage-4-Flatters}
}
```

## Acknowledgements

Unsloth Studio, the Meta Llama model authors, and the course instructor and data contributors.

## Authors

Team 4-Flatters. Repository owner: [salahuddinburhan](https://github.com/salahuddinburhan). 

Team members:
- Munif Haikal
- Salahuddin Burhan
