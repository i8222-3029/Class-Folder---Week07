## 5. Domain closure investigation

Removing the domain-closure axiom (`ForAll(L, Or(L == loc[0], ...))`) and `Distinct(...)` from `build_warehouse_kb_fol()` breaks elimination-based entailment in the manual trace, while some consequences from negative percepts still go through.

### Queries that still work

After TELLing **no creaking** and **no rumbling** at (1,1), `Safe(L2,1)` and `Safe(L1,2)` are still entailed.

- `Adjacent(L1,1, L2,1)` is a ground fact, and `¬Creaking(L1,1)` gives `¬Damaged(L2,1)` by universal instantiation.
- `¬Forklift(L2,1)` is still derived from `¬Rumbling(L1,1)` via the adjacency rule.
- Similarly, after three percepts, `Safe(L2,2)` can still be entailed from `¬Damaged(L2,2)` (from no creaking at (1,2)) and `¬Forklift(L2,2)` (from no rumbling at (2,1)).

### Queries that fail

After TELLing **creaking at (2,1)**, the quantified rule only guarantees:

`∃L' Adjacent(L2,1, L') ∧ Damaged(L')`

With domain closure, this existential must be witnessed by a real grid square, so with `¬Damaged(L1,1)` known the solver can conclude `Damaged(L3,1) ∨ Damaged(L2,2)`.

Without domain closure, `DeclareSort('location')` leaves the sort open-ended. Z3 can invent a phantom location `L_phantom`, set `Adjacent(L2,1, L_phantom)` to true, and satisfy the existential with `Damaged(L_phantom)`.

As a result, the elimination chain collapses:

- `Damaged(L3,1)` cannot be pinned down.
- `Forklift(L1,3)` cannot be forced.
- `Dangerous(L1,3)` cannot be derived.

Any query that depends on eliminating all alternatives to isolate a **specific** square can fail when phantom witnesses are available.

## 6. Reflection

Propositional encoding needs `O(n^2)` grounded biconditionals (effectively one per square per predicate type), totaling about `3n^2` physics sentences on an `n × n` grid.

FOL keeps exactly 3 quantified physics rules regardless of grid size, but still needs:

- `n × n` location constants,
- `O(n^4)` closed-world adjacency assertions, and
- a domain-closure axiom to keep quantifiers over real grid squares only.

FOL is more readable because each law appears once (e.g., “creaking at `L` implies damage adjacent to `L`”), while propositional encoding repeats the same template per square.

Domain closure is mandatory in FOL with `DeclareSort`, because the solver can otherwise invent extra elements. Propositional encoding does not need an explicit closure axiom because its Boolean atoms are already finite and fully grounded.

