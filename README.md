# Problem 3.5 – Building a FOL Agent with Z3

This repository contains my implementation for **Problem 3.5 (Guided)** from the Knowledge & Reasoning notes.

## Implemented Files

- FOL agent implementation: [src/problem_3_5_fol_agent.py](src/problem_3_5_fol_agent.py)
- Task 4 output trace: [src/problem_3_5_task4_trace.txt](src/problem_3_5_task4_trace.txt)
- Task 6 written reflection: [src/problem_3_5_reflection.md](src/problem_3_5_reflection.md)

## What Is Included

The implementation in [src/problem_3_5_fol_agent.py](src/problem_3_5_fol_agent.py) includes:

1. **FOL domain setup**
  - `Location = DeclareSort('Location')`
  - Predicates via `Function(..., BoolSort())`
  - Location constants `L_x_y`
  - Quantified sentence demo (`ForAll`, solver satisfiability check)

2. **Quantified KB builder (`build_warehouse_kb_fol`)**
  - Domain closure with `ForAll` + `Distinct`
  - Closed-world adjacency facts
  - Quantified creaking, rumbling, safety rules
  - Satisfiability check after KB construction

3. **Manual reasoning walkthrough (Task 3)**
  - Replays the `(1,1) -> (2,1) -> (1,2)` percept sequence
  - Verifies safe/dangerous/unknown conclusions
  - Compares FOL conclusions with a propositional baseline encoding

4. **Full agent run (Task 4)**
  - Implements a complete perceive–tell–ask–act loop
  - Records steps and total reward
  - Confirms FOL and propositional runs produce identical outcome on the same layout

5. **Domain closure investigation (Task 5)**
  - Re-runs reasoning with domain closure removed
  - Shows failed entailments and explains phantom-domain models

6. **Reflection (Task 6)**
  - 3–4 sentence comparison of propositional vs. FOL scaling/readability/domain closure

## How to Run

From repository root:

```bash
python src/problem_3_5_fol_agent.py
```

If needed, install dependency:

```bash
pip install z3-solver
```

## Notes

- The code is structured to align with Section 3.7 (FOL Z3 agent) and Section 3.4 (propositional walkthrough).
- If `hazardous_warehouse_env.py` and `hazardous_warehouse_viz.py` are present in the workspace, the same reasoning structure can be mapped directly to that environment.
