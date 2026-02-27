from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from z3 import (
    And,
    Bool,
    BoolSort,
    Const,
    DeclareSort,
    Distinct,
    Exists,
    ForAll,
    Function,
    Not,
    Or,
    Solver,
    unsat,
)

Coord = Tuple[int, int]


def neighbors(coord: Coord, width: int, height: int) -> List[Coord]:
    x, y = coord
    out: List[Coord] = []
    for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
        if 1 <= nx <= width and 1 <= ny <= height:
            out.append((nx, ny))
    return out


@dataclass
class RNExampleWarehouseEnv:
    width: int = 4
    height: int = 4
    start: Coord = (1, 1)

    def __post_init__(self) -> None:
        self.position: Coord = self.start
        self.visited: Set[Coord] = {self.start}
        self.total_reward: int = 0
        self.done: bool = False
        self.steps: int = 0
        self.goal: Coord = (4, 4)
        self.cracked_tiles: Set[Coord] = {(3, 1)}
        self.unstable_tiles: Set[Coord] = {(1, 3)}

    def legal_moves(self, coord: Optional[Coord] = None) -> List[Coord]:
        return neighbors(coord or self.position, self.width, self.height)

    def percepts(self, coord: Optional[Coord] = None) -> Dict[str, bool]:
        origin = coord or self.position
        local_neighbors = neighbors(origin, self.width, self.height)
        creaking = any(n in self.cracked_tiles for n in local_neighbors)
        rumbling = any(n in self.unstable_tiles for n in local_neighbors)
        return {"Creaking": creaking, "Rumbling": rumbling}

    def is_safe(self, coord: Coord) -> bool:
        return coord not in self.cracked_tiles and coord not in self.unstable_tiles

    def step(self, target: Coord) -> Tuple[Coord, int, bool]:
        if target not in self.legal_moves(self.position):
            raise ValueError(f"Illegal move from {self.position} to {target}")

        self.position = target
        self.steps += 1
        self.visited.add(target)

        reward = -1
        if target in self.cracked_tiles or target in self.unstable_tiles:
            reward = -100
            self.done = True
        elif target == self.goal:
            reward = 100
            self.done = True

        self.total_reward += reward
        return self.position, reward, self.done


class WarehouseZ3Agent:
    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.coords: List[Coord] = [
            (x, y) for y in range(1, height + 1) for x in range(1, width + 1)
        ]
        self.loc_names: Dict[Coord, str] = {
            coord: f"L_{coord[0]}_{coord[1]}" for coord in self.coords
        }

        self.Location = DeclareSort("Location")
        self.loc: Dict[Coord, object] = {
            coord: Const(self.loc_names[coord], self.Location) for coord in self.coords
        }

        self.preds = {
            "Adjacent": Function("Adjacent", self.Location, self.Location, BoolSort()),
            "Creaking": Function("Creaking", self.Location, BoolSort()),
            "Rumbling": Function("Rumbling", self.Location, BoolSort()),
            "Damaged": Function("Damaged", self.Location, BoolSort()),
            "Forklift": Function("Forklift", self.Location, BoolSort()),
            "Safe": Function("Safe", self.Location, BoolSort()),
            "Dangerous": Function("Dangerous", self.Location, BoolSort()),
        }
        self.preds["Cracked"] = self.preds["Damaged"]
        self.preds["Unstable"] = self.preds["Forklift"]

        self.solver = Solver()

    def build_warehouse_kb_fol(self, include_domain_closure: bool = True) -> None:
        L = Const("L", self.Location)
        N = Const("N", self.Location)

        if include_domain_closure:
            named_locations = list(self.loc.values())
            self.solver.add(ForAll([L], Or(*[L == item for item in named_locations])))
            self.solver.add(Distinct(*named_locations))

        for c1 in self.coords:
            for c2 in self.coords:
                lhs = self.preds["Adjacent"](self.loc[c1], self.loc[c2])
                is_adj = c2 in neighbors(c1, self.width, self.height)
                self.solver.add(lhs if is_adj else Not(lhs))

        self.solver.add(
            ForAll(
                [L],
                self.preds["Creaking"](L)
                == Exists(
                    [N],
                    And(
                        self.preds["Adjacent"](L, N),
                        self.preds["Damaged"](N),
                    ),
                ),
            )
        )
        self.solver.add(
            ForAll(
                [L],
                self.preds["Rumbling"](L)
                == Exists(
                    [N],
                    And(
                        self.preds["Adjacent"](L, N),
                        self.preds["Forklift"](N),
                    ),
                ),
            )
        )
        self.solver.add(
            ForAll(
                [L],
                self.preds["Safe"](L)
                == And(
                    Not(self.preds["Damaged"](L)),
                    Not(self.preds["Forklift"](L)),
                ),
            )
        )
        self.solver.add(
            ForAll([L], self.preds["Dangerous"](L) == Not(self.preds["Safe"](L)))
        )

    def tell_percepts(self, coord: Coord, creaking: bool, rumbling: bool) -> None:
        symbol = self.loc[coord]
        self.solver.add(
            self.preds["Creaking"](symbol) if creaking else Not(self.preds["Creaking"](symbol))
        )
        self.solver.add(
            self.preds["Rumbling"](symbol) if rumbling else Not(self.preds["Rumbling"](symbol))
        )

    def entails(self, proposition) -> bool:
        self.solver.push()
        self.solver.add(Not(proposition))
        result = self.solver.check()
        self.solver.pop()
        return result == unsat

    def ask_safe(self, coord: Coord) -> bool:
        return self.entails(self.preds["Safe"](self.loc[coord]))

    def ask_dangerous(self, coord: Coord) -> bool:
        return self.entails(self.preds["Dangerous"](self.loc[coord]))

    def ask_unknown(self, proposition) -> bool:
        return not self.entails(proposition) and not self.entails(Not(proposition))

    def choose_action(self, current: Coord, visited: Set[Coord]) -> Coord:
        adjacent = neighbors(current, self.width, self.height)
        safe_unvisited = [c for c in adjacent if c not in visited and self.ask_safe(c)]
        if safe_unvisited:
            return sorted(safe_unvisited)[0]

        safe_visited = [c for c in adjacent if self.ask_safe(c)]
        if safe_visited:
            return sorted(safe_visited)[0]

        unknown_unvisited = [
            c
            for c in adjacent
            if c not in visited
            and self.ask_unknown(self.preds["Safe"](self.loc[c]))
        ]
        if unknown_unvisited:
            return sorted(unknown_unvisited)[0]

        return sorted(adjacent)[0]

    def run_episode(self, env: RNExampleWarehouseEnv, max_steps: int = 40) -> List[str]:
        trace: List[str] = []
        visited: Set[Coord] = {env.position}

        first_obs = env.percepts(env.position)
        self.tell_percepts(env.position, first_obs["Creaking"], first_obs["Rumbling"])
        trace.append(
            f"t=0 pos={env.position} percepts={first_obs} reward=0 total={env.total_reward}"
        )

        for time_step in range(1, max_steps + 1):
            current = env.position
            nxt = self.choose_action(current, visited)
            position, reward, done = env.step(nxt)
            visited.add(position)

            observation = env.percepts(position)
            self.tell_percepts(position, observation["Creaking"], observation["Rumbling"])
            trace.append(
                f"t={time_step} move={nxt} percepts={observation} reward={reward} total={env.total_reward}"
            )

            if done:
                break

        return trace


class WarehousePropositionalAgent:
    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.coords: List[Coord] = [
            (x, y) for y in range(1, height + 1) for x in range(1, width + 1)
        ]
        self.vars: Dict[str, Dict[Coord, object]] = {
            "Creaking": {c: Bool(f"Creaking_{c[0]}_{c[1]}") for c in self.coords},
            "Rumbling": {c: Bool(f"Rumbling_{c[0]}_{c[1]}") for c in self.coords},
            "Cracked": {c: Bool(f"Cracked_{c[0]}_{c[1]}") for c in self.coords},
            "Unstable": {c: Bool(f"Unstable_{c[0]}_{c[1]}") for c in self.coords},
            "Safe": {c: Bool(f"Safe_{c[0]}_{c[1]}") for c in self.coords},
            "Dangerous": {c: Bool(f"Dangerous_{c[0]}_{c[1]}") for c in self.coords},
        }
        self.solver = Solver()

    def build_warehouse_kb_prop(self) -> None:
        for c in self.coords:
            near = neighbors(c, self.width, self.height)
            creak_rhs = Or(*[self.vars["Cracked"][n] for n in near]) if near else False
            rumble_rhs = Or(*[self.vars["Unstable"][n] for n in near]) if near else False
            self.solver.add(self.vars["Creaking"][c] == creak_rhs)
            self.solver.add(self.vars["Rumbling"][c] == rumble_rhs)
            self.solver.add(
                self.vars["Safe"][c]
                == And(Not(self.vars["Cracked"][c]), Not(self.vars["Unstable"][c]))
            )
            self.solver.add(self.vars["Dangerous"][c] == Not(self.vars["Safe"][c]))

    def tell_percepts(self, coord: Coord, creaking: bool, rumbling: bool) -> None:
        self.solver.add(self.vars["Creaking"][coord] if creaking else Not(self.vars["Creaking"][coord]))
        self.solver.add(self.vars["Rumbling"][coord] if rumbling else Not(self.vars["Rumbling"][coord]))

    def entails(self, proposition) -> bool:
        self.solver.push()
        self.solver.add(Not(proposition))
        result = self.solver.check()
        self.solver.pop()
        return result == unsat

    def ask_safe(self, coord: Coord) -> bool:
        return self.entails(self.vars["Safe"][coord])

    def ask_dangerous(self, coord: Coord) -> bool:
        return self.entails(self.vars["Dangerous"][coord])


def configure_rn_example_layout() -> RNExampleWarehouseEnv:
    return RNExampleWarehouseEnv()


def task1_fol_domain_setup_demo() -> str:
    Location = DeclareSort("Location_Demo")
    P = Function("P_demo", Location, BoolSort())
    L1 = Const("L1_demo", Location)
    L = Const("L_demo", Location)

    solver = Solver()
    solver.add(ForAll([L], P(L)))
    solver.add(P(L1))
    sat_result = solver.check()
    return f"Task1 domain setup satisfiable: {sat_result}"  # expected sat


def task3_manual_reasoning_walkthrough(include_domain_closure: bool = True) -> List[str]:
    agent = WarehouseZ3Agent(width=4, height=4)
    agent.build_warehouse_kb_fol(include_domain_closure=include_domain_closure)
    assert agent.solver.check() != unsat

    out: List[str] = []
    out.append(f"KB satisfiable after build: {agent.solver.check()}")

    l11 = (1, 1)
    l21 = (2, 1)
    l12 = (1, 2)
    l31 = (3, 1)
    l22 = (2, 2)
    l13 = (1, 3)

    agent.tell_percepts(l11, creaking=False, rumbling=False)
    out.append(
        "Tell @ (1,1): no creaking, no rumbling | "
        f"safe(2,1)={agent.ask_safe(l21)} safe(1,2)={agent.ask_safe(l12)}"
    )

    agent.tell_percepts(l21, creaking=True, rumbling=False)
    query_safe_31 = agent.ask_safe(l31)
    query_safe_22 = agent.ask_safe(l22)
    unknown_31 = agent.ask_unknown(agent.preds["Safe"](agent.loc[l31]))
    unknown_22 = agent.ask_unknown(agent.preds["Safe"](agent.loc[l22]))
    out.append(
        "Tell @ (2,1): creaking, no rumbling | "
        f"safe(3,1)={query_safe_31} safe(2,2)={query_safe_22} "
        f"unknown(3,1)={unknown_31} unknown(2,2)={unknown_22}"
    )

    agent.tell_percepts(l12, creaking=False, rumbling=True)
    out.append(
        "Tell @ (1,2): no creaking, rumbling | "
        f"safe(2,2)={agent.ask_safe(l22)} "
        f"dangerous(3,1)={agent.ask_dangerous(l31)} "
        f"dangerous(1,3)={agent.ask_dangerous(l13)}"
    )

    return out


def task3_compare_fol_vs_prop() -> List[str]:
    fol = WarehouseZ3Agent(width=4, height=4)
    fol.build_warehouse_kb_fol(include_domain_closure=True)

    prop = WarehousePropositionalAgent(width=4, height=4)
    prop.build_warehouse_kb_prop()

    observations = [
        ((1, 1), False, False),
        ((2, 1), True, False),
        ((1, 2), False, True),
    ]
    for coord, creaking, rumbling in observations:
        fol.tell_percepts(coord, creaking=creaking, rumbling=rumbling)
        prop.tell_percepts(coord, creaking=creaking, rumbling=rumbling)

    queries = [
        ("safe(2,1)", ("safe", (2, 1))),
        ("safe(1,2)", ("safe", (1, 2))),
        ("safe(3,1)", ("safe", (3, 1))),
        ("safe(2,2)", ("safe", (2, 2))),
        ("dangerous(3,1)", ("danger", (3, 1))),
        ("dangerous(1,3)", ("danger", (1, 3))),
    ]

    out: List[str] = ["Task 3 comparison (FOL vs propositional):"]
    for label, (kind, coord) in queries:
        fol_val = fol.ask_safe(coord) if kind == "safe" else fol.ask_dangerous(coord)
        prop_val = prop.ask_safe(coord) if kind == "safe" else prop.ask_dangerous(coord)
        out.append(f"{label}: fol={fol_val} prop={prop_val} match={fol_val == prop_val}")

    return out


def task4_run_full_agent() -> Tuple[List[str], int, int]:
    env = configure_rn_example_layout()
    agent = WarehouseZ3Agent(width=env.width, height=env.height)
    agent.build_warehouse_kb_fol(include_domain_closure=True)
    trace = agent.run_episode(env)
    return trace, env.steps, env.total_reward


def task4_compare_episode_outcome() -> str:
    env_fol = configure_rn_example_layout()
    env_prop = configure_rn_example_layout()

    fol = WarehouseZ3Agent(width=env_fol.width, height=env_fol.height)
    fol.build_warehouse_kb_fol(include_domain_closure=True)
    fol.run_episode(env_fol)

    prop = WarehousePropositionalAgent(width=env_prop.width, height=env_prop.height)
    prop.build_warehouse_kb_prop()

    prop_visited: Set[Coord] = {env_prop.position}
    first_obs = env_prop.percepts(env_prop.position)
    prop.tell_percepts(env_prop.position, first_obs["Creaking"], first_obs["Rumbling"])
    while not env_prop.done and env_prop.steps < 40:
        current = env_prop.position
        adjacent = neighbors(current, env_prop.width, env_prop.height)
        safe_unvisited = [c for c in adjacent if c not in prop_visited and prop.ask_safe(c)]
        if safe_unvisited:
            nxt = sorted(safe_unvisited)[0]
        else:
            safe_visited = [c for c in adjacent if prop.ask_safe(c)]
            if safe_visited:
                nxt = sorted(safe_visited)[0]
            else:
                unknown_unvisited = [
                    c
                    for c in adjacent
                    if c not in prop_visited
                    and not prop.entails(prop.vars["Safe"][c])
                    and not prop.entails(Not(prop.vars["Safe"][c]))
                ]
                nxt = sorted(unknown_unvisited)[0] if unknown_unvisited else sorted(adjacent)[0]

        new_pos, _, _ = env_prop.step(nxt)
        prop_visited.add(new_pos)
        obs = env_prop.percepts(new_pos)
        prop.tell_percepts(new_pos, obs["Creaking"], obs["Rumbling"])

    matched = env_fol.steps == env_prop.steps and env_fol.total_reward == env_prop.total_reward
    return (
        f"Task 4 comparison: fol_steps={env_fol.steps}, prop_steps={env_prop.steps}, "
        f"fol_reward={env_fol.total_reward}, prop_reward={env_prop.total_reward}, match={matched}"
    )


def task5_domain_closure_investigation() -> List[str]:
    with_closure = task3_manual_reasoning_walkthrough(include_domain_closure=True)
    without_closure = task3_manual_reasoning_walkthrough(include_domain_closure=False)

    lines = ["With domain closure:"] + with_closure + ["", "Without domain closure:"] + without_closure
    lines.append(
        "Explanation: without ForAll domain-closure, Z3 can satisfy creaking/rumbling using unnamed Location "
        "objects not equal to any grid constant. Those fresh objects can carry Damaged/Forklift truth values and "
        "adjacency links to observed squares, so entailments about named cells (e.g., dangerous(3,1), dangerous(1,3)) "
        "may fail."
    )
    return lines


def task6_reflection() -> str:
    return (
        "Propositional encoding grows with one grounded variable and rule instance per cell (and often per edge), "
        "so rule count increases quickly as the grid expands. FOL encoding keeps a small, fixed set of quantified "
        "rules and moves most growth into facts (location constants and adjacency), which scales more gracefully. "
        "FOL rules are usually more readable because each physics law appears once, while propositional versions repeat "
        "the same pattern many times. Domain closure is essential in FOL so quantified variables range only over real "
        "grid squares; propositional encoding does not need it because its symbols are already fully grounded to the grid."
    )


def write_deliverables() -> None:
    trace, steps, reward = task4_run_full_agent()
    task4_output_path = "src/problem_3_5_task4_trace.txt"
    with open(task4_output_path, "w", encoding="utf-8") as fp:
        fp.write("Task 4: FOL WarehouseZ3Agent trace\n")
        for line in trace:
            fp.write(f"{line}\n")
        fp.write(f"steps={steps}\n")
        fp.write(f"total_reward={reward}\n")
        fp.write(task4_compare_episode_outcome() + "\n")

    reflection_path = "src/problem_3_5_reflection.md"
    with open(reflection_path, "w", encoding="utf-8") as fp:
        fp.write(task6_reflection() + "\n")


def main() -> None:
    print(task1_fol_domain_setup_demo())
    print("\nTask 3: Manual reasoning with FOL KB")
    for line in task3_manual_reasoning_walkthrough(include_domain_closure=True):
        print(line)

    print("\nTask 5: Domain closure investigation")
    for line in task5_domain_closure_investigation():
        print(line)

    trace, steps, reward = task4_run_full_agent()
    print("\nTask 4: Full agent run")
    for line in trace:
        print(line)
    print(f"steps={steps}")
    print(f"total_reward={reward}")
    print(task4_compare_episode_outcome())

    print("\nTask 3: FOL vs propositional conclusion match")
    for line in task3_compare_fol_vs_prop():
        print(line)

    print("\nTask 6 Reflection")
    print(task6_reflection())

    write_deliverables()


if __name__ == "__main__":
    main()
