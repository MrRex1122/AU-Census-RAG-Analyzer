# Query Examples and Expected Style

Use these examples in CLI, Streamlit, or evaluation scripts.

## 1) Average income for Wollongong CS grads
Question:
```text
Avg income Wollongong CS grads?
```
Expected answer style:
```text
Average weekly income is about AUD <number> (annualized AUD <number>) based on <n> records ...
```

## 2) Engineering in Dapto
Question:
```text
Average weekly income for Engineering Bachelor residents in Dapto?
```
Expected answer style:
```text
Average weekly income is about AUD <number> ... for Dapto, Engineering, Bachelor.
```

## 3) Health in Fairy Meadow
Question:
```text
Average income for Health Bachelor in Fairy Meadow?
```
Expected answer style:
```text
Average weekly income is about AUD <number> ...
```

## 4) More open-ended ask
Question:
```text
Give a short income snapshot for Business graduates in Shellharbour.
```
Expected behavior:
- Structured numeric answer if average-income intent is detected.
- Otherwise a model summary (if LLM mode is enabled and model loads).

## Source validation checklist
For every answer, inspect:
- `row_id`
- `suburb`
- `field_of_study`
- numeric consistency with source snippets