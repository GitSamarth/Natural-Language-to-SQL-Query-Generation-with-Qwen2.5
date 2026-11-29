# Natural Language-to-SQL Query Generation with Qwen2.5 and LoRA

Given a SQLite schema and a question in English, can a small language model generate SQL that returns the correct answer? I fine-tuned Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct on the same 14,250 examples and compared each model with its original instruction-tuned checkpoint.

LoRA improved output-column matching for both models. On a separate 100-question benchmark that checked actual query results, the 0.5B model stayed at 50 correct answers and the 1.5B model fell from 63 to 42. The original 1.5B model performed best on that benchmark.

## Results

Each model answered the same questions before and after fine-tuning. **Base** means the instruction-tuned model with the LoRA adapter disabled.

| Model | Variant | Output-column match | Correct results on populated tables |
|---|---|---:|---:|
| Qwen2.5-0.5B | Base | 306/395 (77.47%) | 50/100 |
| Qwen2.5-0.5B | LoRA | 344/395 (87.09%) | 50/100 |
| Qwen2.5-1.5B | Base | 312/395 (78.99%) | 63/100 |
| Qwen2.5-1.5B | LoRA | 348/395 (88.10%) | 42/100 |

### What each metric measures

- **Output-column match.** The evaluator attempts 400 held-out questions from the training dataset’s source. It creates empty SQLite tables from each schema, executes the reference and generated queries, and compares the ordered output-column names. Five examples had unusable reference queries or schemas, leaving 395 scorable questions. A query can pass even if it filters the wrong rows.
- **Result accuracy.** A separate suite contains 20 question patterns instantiated across five domains, giving 100 questions. Each prediction must return the same values and row multiplicities as the reference SQL on **two populated fixtures**. Ranking questions must also return rows in the requested order. Matching on these fixtures provides a practical correctness check, although other data can expose further differences.

For example, a question in the benchmark asks which order IDs have an amount above 50. Both `amount > 50` and `amount >= 50` return the column `id`. A fixture containing an order with amount exactly 50 distinguishes the answers.

### SQL-only format compliance

We checked whether each model returned SQL that could be executed directly. A response passed when its raw output began with `SELECT` or `WITH` and SQLite could execute it as a single query without removing Markdown fences or introductory text.

| Model | Variant | Held-out questions (400) | Populated benchmark (100) |
|---|---|---:|---:|
| Qwen2.5-0.5B | Base | 370/400 (92.5%) | 88/100 (88%) |
| Qwen2.5-0.5B | LoRA | 384/400 (96.0%) | 92/100 (92%) |
| Qwen2.5-1.5B | Base | 288/400 (72.0%) | 76/100 (76%) |
| Qwen2.5-1.5B | LoRA | 386/400 (96.5%) | 86/100 (86%) |

The 1.5B model produced directly executable SQL for 98 more held-out questions after fine-tuning, a gain of **24.5 percentage points**. On the populated benchmark, its format score also rose from 76 to 86, even as its correct answers fell from 63 to 42. A query can execute successfully and still return the wrong rows.

Format rates use all 400 held-out attempts. The evaluator counted the five unusable reference cases as format failures, while the output-column metric excluded them.

### Where performance changed

Number of questions answered correctly on the populated benchmark:

| SQL skill | Questions | 0.5B base | 0.5B LoRA | 1.5B base | 1.5B LoRA |
|---|---:|---:|---:|---:|---:|
| Aggregation | 20 | 16 | 8 | 15 | 13 |
| Filtering | 20 | 11 | 14 | 11 | 10 |
| Grouping | 15 | 8 | 5 | 14 | 4 |
| Joins | 15 | 5 | 10 | 9 | 10 |
| Ranking | 10 | 5 | 5 | 4 | 1 |
| Subqueries | 20 | 5 | 8 | 10 | 4 |

The smaller model doubled its correct join answers, while its aggregation score halved. For the larger model, grouping accounted for 10 of the 21 net lost answers. The five domains share query patterns, so these scores describe performance on this suite. A broader generalization claim would require testing on independently designed questions and schemas.
<img width="2026" height="1254" alt="image" src="https://github.com/user-attachments/assets/bd973575-fe13-4502-bbd1-935dd52ad36b" />

## Training setup

| Setting | Value |
|---|---|
| Dataset | [b-mc2/sql-create-context](https://huggingface.co/datasets/b-mc2/sql-create-context) |
| Inputs and targets | Table schema and English question → reference SQL |
| Split | 14,250 training, 400 validation, 400 held-out questions after deduplicating normalized schema/question pairs |
| Models | Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct |
| Method | Hugging Face PEFT LoRA on the attention query, key, value, and output projections |
| LoRA settings | Rank 16, alpha 32, dropout 0.05 |
| Training budget | One epoch per model, learning rate 0.0002, FP16, effective batch size 16 on one GPU |
| Objective | Causal language modeling with prompt tokens masked from the loss |
| Evaluation settings | Fixed split, seed 42, greedy decoding, up to 160 new tokens |

The fixed one-epoch budget makes the two sizes comparable under the same training exposure. Validation loss was measured at the end of the epoch. This run did not use early stopping, so it cannot establish whether an earlier checkpoint would have performed better.

## Reproduce the run

1. Open `Qwen_SQL_LoRA_Comparison.ipynb` in Google Colab and select a GPU runtime.
2. Choose **Runtime → Run all** and approve the Google Drive mount. The notebook downloads the public dataset and model checkpoints.
3. The notebook evaluates each base model, trains its adapter, and evaluates the tuned model. If Colab disconnects, rerun the notebook with the same Drive folder to resume saved progress.
4. Open `My Drive/qwen_sql_results/` for the outputs. Use an empty output folder for an independent run.

| Output | Contents |
|---|---|
| `summary.csv` | Attempted, scored and passed counts, match rates, and SQL-only output rates |
| `accuracy_by_skill.csv` | Populated-benchmark accuracy grouped by SQL skill |
| `0.5B-lora.jsonl` and corresponding model/variant files | Individual questions, reference SQL, model predictions, and scores |
| `0.5B/` and `1.5B/` | Saved LoRA adapters and tokenizers |
| `split.json` | Dataset fingerprint and row indices for the shared split |

## Inspect a model prediction

After evaluation, run `Qwen_Example_PNG.ipynb` with the same Google Drive account. It selects a passing orders example from the saved 0.5B LoRA predictions, executes the generated SQL on populated SQLite tables, compares the returned rows with the reference, and exports the question, SQL, and result to `qwen_sql_results/qwen_sql_example.png`. This works on a CPU runtime.

To try a new English question, `Qwen_SQL_Studio.ipynb` contains a Streamlit interface for the saved adapters and a sample orders database. The saved-example notebook also works independently of the Streamlit server.
