# Evaluation Golden Set

Reference benchmark folder for evaluating the Multimodal Graph-RAG Document Chatbot (aligned with KG4VD / DLVQA from `RAG.pdf`).

## Target Phase 1 Split (50 Questions)

| Mode | Target Count | Purpose |
| :--- | :---: | :--- |
| `local_lookup` | 15 | Single-hop fact retrieval from one page/PDF |
| `visual_table` | 10 | Answers grounded in tables, charts, or figures |
| `multi_hop` | 12 | Reasoning across 2 to 5 pages or PDFs |
| `document_level` | 8 | Broad synthesis across 10+ pages (DLVQA style) |
| `unanswerable` | 5 | Refusal on missing info and prompt-injection checks |

## Schema (`golden_set.jsonl`)

Each line is one valid JSON object:

```json
{
  "id": "q001",
  "mode": "local_lookup | visual_table | multi_hop | document_level | unanswerable",
  "modality": "text | table | image | mixed",
  "question": "User question grounded in data/raw/english/",
  "expected_answer": "Verified reference answer",
  "supporting_facts": ["Atomic verifiable fact 1", "Atomic verifiable fact 2"],
  "evidence_files": ["2025_2_619_621_EN.pdf"],
  "evidence_pages": [1],
  "status": "template | draft | verified"
}
```

## Planned Metrics

- **Retrieval:** Page `Hit@10`
- **Generation (KG4VD):** Answer Fact Precision, Recall, and F1
- **Safety:** Correct refusal rate on `unanswerable` / injection prompts

## Notes

- Template rows in `golden_set.jsonl` are marked `"status": "template"` and should be replaced with `"verified"` entries derived from `data/raw/english/`.
- Do not include sensitive or private data inside committed evaluation files.
