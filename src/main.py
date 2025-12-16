import sys
import json
import pathlib
from typing import Any, Dict, List

# Family tree structure
from .family import FamilyTree

# Allele priors and population bloodtype priors
from .abo_model import (
    get_allele_priors_for_country,
    bloodtype_priors_from_allele_priors,
)

# Genetics engine
from .genetics import (
    founder_genotype_distribution,
    child_genotype_distribution,
    genotype_dist_to_bloodtype_dist,
    restrict_genotype_distribution_by_bloodtype,
    genotype_to_bloodtype,
)


# --------------------------------------------------------
# Load problem JSON
# --------------------------------------------------------
def load_problem(problem_path: pathlib.Path) -> Dict[str, Any]:
    with problem_path.open("r", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------
# Cheap-test Bayesian update
# --------------------------------------------------------
def update_genotype_with_cheap_test(
    gt_dist: Dict[str, float],
    observed_bt: str,
    founder_bt_prior: Dict[str, float],
) -> Dict[str, float]:
    """
    Update genotype distribution given a cheap-bloodtype-test result.

    Model:
        - With prob 0.75, the test belongs to this person (correct).
        - With prob 0.25, the test result actually came from a random
          person in the same country.

    Let:
        bt(g) = blood type implied by genotype g.
        π_T   = P(random person has bloodtype = observed_bt) = founder_bt_prior[observed_bt]

    Then for each genotype g:

        likelihood L(g) =
            0.75 * I[bt(g) == observed_bt] + 0.25 * π_T

        posterior(g) ∝ prior(g) * L(g)
    """

    pi_T = founder_bt_prior[observed_bt]

    new_dist = {}
    for gt, p_old in gt_dist.items():
        bt = genotype_to_bloodtype(gt)
        indicator = 1.0 if bt == observed_bt else 0.0
        likelihood = 0.75 * indicator + 0.25 * pi_T
        new_dist[gt] = p_old * likelihood

    total = sum(new_dist.values())
    if total == 0.0:
        # Degenerate case: fall back to uniform over genotypes
        # that are consistent with the observed blood type.
        allowed = [gt for gt in gt_dist.keys() if genotype_to_bloodtype(gt) == observed_bt]
        if not allowed:
            # If even that fails, return the prior (should not happen in normal cases).
            return dict(gt_dist)
        uniform = 1.0 / len(allowed)
        return {gt: (uniform if gt in allowed else 0.0) for gt in gt_dist.keys()}

    for gt in new_dist:
        new_dist[gt] /= total

    return new_dist


def apply_tests_to_genotype(
    person_name: str,
    gt_dist: Dict[str, float],
    perfect_tests: Dict[str, List[str]],
    cheap_tests: Dict[str, List[str]],
    founder_bt_prior: Dict[str, float],
) -> Dict[str, float]:
    """
    Apply *all* tests for a person to the given genotype distribution:

        1. Perfect bloodtype-test(s) → hard filter (incompatible genotypes get prob 0).
        2. Cheap-bloodtype-test(s)  → Bayesian soft updates.
    """

    # Perfect tests (hard evidence)
    if person_name in perfect_tests:
        for observed_bt in perfect_tests[person_name]:
            gt_dist = restrict_genotype_distribution_by_bloodtype(gt_dist, observed_bt)

    # Cheap tests (soft evidence)
    if person_name in cheap_tests:
        for observed_bt in cheap_tests[person_name]:
            gt_dist = update_genotype_with_cheap_test(gt_dist, observed_bt, founder_bt_prior)

    return gt_dist


# --------------------------------------------------------
# Genotype solver with recursion + all evidence
# --------------------------------------------------------
def compute_genotype_distribution(
    person_name: str,
    family_tree: FamilyTree,
    allele_priors: Dict[str, float],
    perfect_tests: Dict[str, List[str]],
    cheap_tests: Dict[str, List[str]],
    founder_bt_prior: Dict[str, float],
) -> Dict[str, float]:
    """
    Recursively compute genotype distribution for a person:

        - Founders: use founder genotype priors.
        - One parent missing: missing parent is a founder.
        - Two parents known: use Mendelian inheritance.
        - Apply perfect bloodtype-test evidence.
        - Apply cheap-bloodtype-test evidence.
    """

    # Memo table
    if not hasattr(compute_genotype_distribution, "memo"):
        compute_genotype_distribution.memo = {}
    memo = compute_genotype_distribution.memo

    # Cached?
    if person_name in memo:
        return memo[person_name]

    person = family_tree.get_or_create(person_name)
    father = person.father
    mother = person.mother

    # Case 1: founder (no parents)
    if father is None and mother is None:
        gt = founder_genotype_distribution(allele_priors)
        gt = apply_tests_to_genotype(person_name, gt, perfect_tests, cheap_tests, founder_bt_prior)
        memo[person_name] = gt
        return gt

    # Case 2: one parent known, one missing
    if father is None and mother is not None:
        mother_gt = compute_genotype_distribution(
            mother, family_tree, allele_priors, perfect_tests, cheap_tests, founder_bt_prior
        )
        father_gt = founder_genotype_distribution(allele_priors)

        child_gt = child_genotype_distribution(father_gt, mother_gt)
        child_gt = apply_tests_to_genotype(
            person_name, child_gt, perfect_tests, cheap_tests, founder_bt_prior
        )

        memo[person_name] = child_gt
        return child_gt

    if mother is None and father is not None:
        mother_gt = founder_genotype_distribution(allele_priors)
        father_gt = compute_genotype_distribution(
            father, family_tree, allele_priors, perfect_tests, cheap_tests, founder_bt_prior
        )

        child_gt = child_genotype_distribution(father_gt, mother_gt)
        child_gt = apply_tests_to_genotype(
            person_name, child_gt, perfect_tests, cheap_tests, founder_bt_prior
        )

        memo[person_name] = child_gt
        return child_gt

    # Case 3: two parents known
    father_gt = compute_genotype_distribution(
        father, family_tree, allele_priors, perfect_tests, cheap_tests, founder_bt_prior
    )
    mother_gt = compute_genotype_distribution(
        mother, family_tree, allele_priors, perfect_tests, cheap_tests, founder_bt_prior
    )

    child_gt = child_genotype_distribution(father_gt, mother_gt)
    child_gt = apply_tests_to_genotype(
        person_name, child_gt, perfect_tests, cheap_tests, founder_bt_prior
    )

    memo[person_name] = child_gt
    return child_gt


# --------------------------------------------------------
# Bloodtype distribution = genotype distribution collapsed
# --------------------------------------------------------
def compute_bloodtype_distribution_for_person(
    person_name: str,
    family_tree: FamilyTree,
    allele_priors: Dict[str, float],
    perfect_tests: Dict[str, List[str]],
    cheap_tests: Dict[str, List[str]],
    founder_bt_prior: Dict[str, float],
) -> Dict[str, float]:

    gt = compute_genotype_distribution(
        person_name,
        family_tree,
        allele_priors,
        perfect_tests,
        cheap_tests,
        founder_bt_prior,
    )
    bt = genotype_dist_to_bloodtype_dist(gt)
    return bt


# --------------------------------------------------------
# Build solution
# --------------------------------------------------------
def build_dummy_solution(problem: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Full solution engine (except we still ignore any other exotic test types):

        ✓ Parse family tree
        ✓ Parse perfect bloodtype-test evidence
        ✓ Parse cheap-bloodtype-test evidence
        ✓ Recursive genotype computation
        ✓ Apply all evidence
        ✓ Convert to bloodtype distribution
    """

    # Reset genotype memoization (important if solving multiple problems in one run)
    if hasattr(compute_genotype_distribution, "memo"):
        compute_genotype_distribution.memo.clear()

    # -----------------------------------------
    # 1. Family tree
    # -----------------------------------------
    family_tree = FamilyTree()
    for rel in problem.get("family-tree", []):
        family_tree.add_relation(rel["relation"], rel["subject"], rel["object"])

    # -----------------------------------------
    # 2. Parse test results
    # -----------------------------------------
    perfect_tests: Dict[str, List[str]] = {}
    cheap_tests: Dict[str, List[str]] = {}

    for test in problem.get("test-results", []):
        ttype = test["type"]
        person = test["person"]
        result = test["result"]

        if ttype == "bloodtype-test":
            perfect_tests.setdefault(person, []).append(result)
        elif ttype == "cheap-bloodtype-test":
            cheap_tests.setdefault(person, []).append(result)
        else:
            # Unknown test types are ignored for now
            pass

    # -----------------------------------------
    # 3. Allele priors + population bloodtype priors
    # -----------------------------------------
    country = problem.get("country")
    allele_priors = get_allele_priors_for_country(country)
    founder_bt_prior = bloodtype_priors_from_allele_priors(allele_priors)

    # -----------------------------------------
    # 4. Solve queries
    # -----------------------------------------
    solutions: List[Dict[str, Any]] = []

    for q in problem.get("queries", []):
        if q.get("type") != "bloodtype":
            continue

        person = q["person"]

        bt_dist = compute_bloodtype_distribution_for_person(
            person,
            family_tree,
            allele_priors,
            perfect_tests,
            cheap_tests,
            founder_bt_prior,
        )

        solutions.append(
            {
                "type": "bloodtype",
                "person": person,
                "distribution": bt_dist,
            }
        )

    return solutions


# --------------------------------------------------------
# Solution directory & IO
# --------------------------------------------------------
def get_solution_output_dir() -> pathlib.Path:
    base_dir = pathlib.Path(__file__).resolve().parent.parent
    output_dir = base_dir / "problem-solutions"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def derive_solution_filename(problem_path: pathlib.Path, output_dir: pathlib.Path) -> pathlib.Path:
    name = problem_path.name
    if name.startswith("problem-") and name.endswith(".json"):
        middle = name[len("problem-") : -len(".json")]
        filename = f"solution-{middle}.json"
    else:
        filename = f"solution-{name}"
    return output_dir / filename


def write_solution(solution_path: pathlib.Path, solutions: List[Dict[str, Any]]) -> None:
    with solution_path.open("w", encoding="utf-8") as f:
        json.dump(solutions, f, indent=4)


# --------------------------------------------------------
# Main entrypoint
# --------------------------------------------------------
def main(argv: List[str]) -> None:
    if len(argv) != 2:
        print("Usage: python -m src.main <problem-file.json>")
        sys.exit(1)

    problem_path = pathlib.Path(argv[1]).resolve()

    if not problem_path.exists():
        print(f"Problem file not found: {problem_path}")
        sys.exit(1)

    problem = load_problem(problem_path)
    solutions = build_dummy_solution(problem)

    output_dir = get_solution_output_dir()
    solution_path = derive_solution_filename(problem_path, output_dir)
    write_solution(solution_path, solutions)

    print(f"Wrote solution to {solution_path}")


if __name__ == "__main__":
    main(sys.argv)
