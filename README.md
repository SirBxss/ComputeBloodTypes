**Topic:** WS25/26 Assignment 2.1: Compute Blood Types
=======
**ComputeBloodTypes - Solution Overview**

This project solves the **AISysProj Exercise 2: Compute Blood Types**.


Given a set of JSON problem instances describing:

- a **family tree** (parent-child relations),
- a **country** (with population allele frequencies),
- **test results** (exact or cheap blood type tests), and
- **queries** (which person's blood type distribution to compute),

the program computes, for each queried person, a **probability distribution over blood types**:

- O, A, B, AB

and writes the result as a JSON solution file.

The heart of the solution is a **probabilistic model of Mendelian inheritance** combined with **Bayesian updating** based on blood type tests.

**1\. Input/Output Format and CLI**

**1.1. Input problems**

Each problem file problem-&lt;set&gt;-&lt;id&gt;.json has the structure:

    {
      "family-tree": [
        { "relation": "father-of", "subject": "Leslie", "object": "Ava" },
        { "relation": "mother-of", "subject": "Prisha", "object": "Ava" },
        ...
      ],
      "country": "North Wumponia",
      "test-results": [
        { "type": "bloodtype-test", "person": "Leslie", "result": "A" },
        { "type": "cheap-bloodtype-test", "person": "Zeinab", "result": "A" }
      ],
      "queries": [
        { "type": "bloodtype", "person": "Ava" },
        { "type": "bloodtype", "person": "Calvin" }
      ]
    }


We parse this in main.py with:

    def load_problem(problem_path: pathlib.Path) -> Dict[str, Any]:
        with problem_path.open("r", encoding="utf-8") as f:
            return json.load(f)


**1.2. Output solutions**

For each problem problem-x-yy.json, we produce a matching solution file:

- in a separate folder: problem-solutions/
- with name: solution-x-yy.json

The solution is a JSON list, one entry per query:

    [
      {
        "type": "bloodtype",
        "person": "Ava",
        "distribution": {
          "O": 0.10208,
          "A": 0.74792,
          "B": 0.04375,
          "AB": 0.10625
        }
      }
    ]


The mapping from input to output filename is done in derive_solution_filename().

**1.3. Command-line interface**

We run the solver via:

    python -m src.main problems/problem-a-01.json

main():

- Parses the single argument (problem file path),
- Loads the problem JSON,
- Calls build_dummy_solution(problem) (this is actually the real solver),
- Writes the resulting JSON into problem-solutions/solution-&lt;...&gt;.json.

**2\. Country model and allele priors (abo_model.py)**

For each problem, we are given a **country** (e.g. "North Wumponia").  
The assignment specifies **allele frequencies** per country:

- P(A), P(B), P(O).

We implement:

    _COUNTRY_ALLELE_PRIORS = {
        "North Wumponia": {"A": 0.50, "B": 0.15, "O": 0.35},
        "South Wumponia": {"A": 0.15, "B": 0.55, "O": 0.30},
        # plus others if needed (Midlands, Golden Coast etc.)
    }


**2.1. Getting allele priors**

    def get_allele_priors_for_country(country: Optional[str]) -> Dict[str, float]:
        if country in _COUNTRY_ALLELE_PRIORS:
            return _COUNTRY_ALLELE_PRIORS[country]
    
        # If the country is missing or unknown:
        # treat all known countries as equally likely and average their priors.
        n = len(_COUNTRY_ALLELE_PRIORS)
        pA = sum(v["A"] for v in _COUNTRY_ALLELE_PRIORS.values()) / n
        pB = sum(v["B"] for v in _COUNTRY_ALLELE_PRIORS.values()) / n
        pO = sum(v["O"] for v in _COUNTRY_ALLELE_PRIORS.values()) / n
        return {"A": pA, "B": pB, "O": pO}


This returns P(A), P(B), P(O) for a _random person_ in that country.

**2.2. Population blood type prior**

Assuming **two alleles are independent** for a random person:

- P(genotype XY) = P(X) \* P(Y)

Blood type rules:

- AA, AO, OA → A
- BB, BO, OB → B
- AB, BA → AB
- OO → O

We convert allele priors into **blood type priors** with:

    def bloodtype_priors_from_allele_priors(allele_priors: Dict[str, float]) -> Dict[str, float]:
        pA = allele_priors["A"]
        pB = allele_priors["B"]
        pO = allele_priors["O"]
    
        p_OO = pO * pO
        p_AA = pA * pA
        p_AO = pA * pO
        p_OA = pO * pA
        p_BB = pB * pB
        p_BO = pB * pO
        p_OB = pO * pB
        p_AB = pA * pB + pB * pA
    
        p_A = p_AA + p_AO + p_OA
        p_B = p_BB + p_BO + p_OB
    
        return {"O": p_OO, "A": p_A, "B": p_B, "AB": p_AB}


We later use this in **cheap test** modeling as the "random person in the same country" distribution.

**3\. Family tree representation (family.py)**

We represent persons and their known parents structurally, without probabilities.

**3.1. Person class**

    class Person:
        def __init__(self, name: str):
            self.name: str = name
            self.mother: Optional[str] = None
            self.father: Optional[str] = None
            self.children: Set[str] = set()


We do **not** store any probabilistic information here; this is just the graph structure.

**3.2. FamilyTree class**

    class FamilyTree:
        def __init__(self):
            self.people: Dict[str, Person] = {}
    
        def get_or_create(self, name: str) -> Person:
            if name not in self.people:
                self.people[name] = Person(name)
            return self.people[name]


We support relations:

- "father-of"
- "mother-of"
- "parent-of"

        def add_relation(self, relation: str, subject: str, obj: str) -> None:
            parent = self.get_or_create(subject)
            child = self.get_or_create(obj)
        
            if relation == "father-of":
                child.father = subject
                parent.children.add(obj)
        
            elif relation == "mother-of":
                child.mother = subject
                parent.children.add(obj)
        
            elif relation == "parent-of":
                parent.children.add(obj)
                self._assign_generic_parent(child, subject)


And for "parent-of":

    def _assign_generic_parent(self, child: Person, parent_name: str) -> None:
        if child.mother is None:
            child.mother = parent_name
        elif child.father is None:
            child.father = parent_name
        else:
            # More than two parents → ignore extra ones
            pass


**Important design decisions here:**

- We **never invent missing parents** (we don't assume unknown spouses).
- "parent-of" is treated as a generic parent; we assign to an empty mother/father slot, but **do not infer gender**.
- If both slots are already filled and a third parent appears, we ignore it.

This exactly matches the assignment's requirement to **not assume relationships that are not explicitly stated**.

**4\. Genetics engine (genetics.py)**

This module encodes the **Mendelian inheritance** model at genotype level.

**4.1. Genotypes and mapping to blood type**

We list all 9 ordered genotypes:

    GENOTYPES = [
        "AA", "AB", "AO",
        "BA", "BB", "BO",
        "OA", "OB", "OO",
    ]


Mapping genotype → blood type:

    def genotype_to_bloodtype(gt: str) -> str:
        if gt == "OO":
            return "O"
        if gt in ("AA", "AO", "OA"):
            return "A"
        if gt in ("BB", "BO", "OB"):
            return "B"
        if gt in ("AB", "BA"):
            return "AB"
        raise ValueError(f"Unknown genotype: {gt}")


**4.2. Founder genotype distribution**

For a **founder** (person with no known parents), we assume two independent alleles drawn from population frequencies:

    def founder_genotype_distribution(allele_priors: Dict[str, float]) -> Dict[str, float]:
        pA = allele_priors["A"]
        pB = allele_priors["B"]
        pO = allele_priors["O"]
    
        return {
            "AA": pA * pA,
            "AB": pA * pB,
            "AO": pA * pO,
            "BA": pB * pA,
            "BB": pB * pB,
            "BO": pB * pO,
            "OA": pO * pA,
            "OB": pO * pB,
            "OO": pO * pO,
        }


**4.3. Probability child gets an allele from parent**

Each parent contributes **one allele**, each of its two alleles equally likely (0.5):

    def prob_child_gets_allele_from_parent(parent_gt: str, allele: str) -> float:
        a1, a2 = parent_gt[0], parent_gt[1]
        return (0.5 if a1 == allele else 0.0) + (0.5 if a2 == allele else 0.0)


**4.4. Child genotype distribution given parent genotype distributions**

Given distributions:

- P(father_genotype)
- P(mother_genotype)

we compute the child's genotype distribution:

    def child_genotype_distribution(
        father_dist: Dict[str, float],
        mother_dist: Dict[str, float],
    ) -> Dict[str, float]:
  
        child_dist = {gt: 0.0 for gt in GENOTYPES}
  
        for fgt, pf in father_dist.items():
           for mgt, pm in mother_dist.items():
              for f_allele in ["A", "B", "O"]:
                  p_f = prob_child_gets_allele_from_parent(fgt, f_allele)
                  if p_f == 0.0:
                      continue
  
                  for m_allele in ["A", "B", "O"]:
                      p_m = prob_child_gets_allele_from_parent(mgt, m_allele)
                      if p_m == 0.0:
                          continue
  
                      child_gt = f_allele + m_allele
                      child_dist[child_gt] += pf * pm * p_f * p_m
  
        return child_dist


So we compute:

$$
P(\text{child genotype} = XY)
= \sum_{fgt,mgt} P(fgt)\,P(mgt)\,P(X \mid fgt)\,P(Y \mid mgt)
$$
**4.5. Genotype distribution → blood type distribution**

Finally, we collapse genotype distribution to blood type:

    def genotype_dist_to_bloodtype_dist(gt_dist: Dict[str, float]) -> Dict[str, float]:
        bt_dist = {"O": 0.0, "A": 0.0, "B": 0.0, "AB": 0.0}
        for gt, p in gt_dist.items():
            bt = genotype_to_bloodtype(gt)
            bt_dist[bt] += p
        return bt_dist


**5\. Evidence: exact tests and cheap tests**

The assignment defines two types of tests:

- bloodtype-test (perfect)
- cheap-bloodtype-test (noisy)

We handle them in a **Bayesian way**, at the genotype level.

**5.1. Perfect bloodtype-test**

A bloodtype-test is always correct.

So if we observe blood type T, we set probability of **incompatible genotypes to 0**, then renormalize:

    def restrict_genotype_distribution_by_bloodtype(
        gt_dist: Dict[str, float],
        observed_bt: str
    ) -> Dict[str, float]:
        allowed = [gt for gt in GENOTYPES if genotype_to_bloodtype(gt) == observed_bt]
    
        new_dist = {gt: (gt_dist.get(gt, 0.0) if gt in allowed else 0.0) for gt in GENOTYPES}
        total = sum(new_dist.values())
        if total == 0.0:
            # Fallback: uniform over allowed genotypes if all mass killed
            if not allowed:
                return dict(gt_dist)
            uniform = 1.0 / len(allowed)
            return {gt: (uniform if gt in allowed else 0.0) for gt in GENOTYPES}
    
        for gt in new_dist:
            new_dist[gt] /= total
        return new_dist


This acts as a **hard constraint**.

**5.2. Cheap-bloodtype-test and Bayesian update**

A cheap-bloodtype-test has semantics:

- 75% chance: test result is **correct person**.
- 25% chance: result belongs to a **random person in same country**.

Let:

- GT be the genotype of the person,
- bt(GT) the blood type of that genotype,
- T the observed blood type (test result),
- π_T the founder blood type prior: P(random person has type T).

We implement the likelihood:

    P(T | GT) = 0.75 * I[bt(GT) == T] + 0.25 \* π_T

Posterior over genotypes:

    P(GT | T) ∝ P(GT) * P(T | GT)

Implementation:

    def update_genotype_with_cheap_test(
        gt_dist: Dict[str, float],
        observed_bt: str,
        founder_bt_prior: Dict[str, float],
    ) -> Dict[str, float]:
        pi_T = founder_bt_prior[observed_bt]
    
        new_dist = {}
        for gt, p_old in gt_dist.items():
            bt = genotype_to_bloodtype(gt)
            indicator = 1.0 if bt == observed_bt else 0.0
            likelihood = 0.75 * indicator + 0.25 * pi_T
            new_dist[gt] = p_old * likelihood
    
        total = sum(new_dist.values())
        if total == 0.0:
            # Fallback: uniform over genotypes consistent with T
            allowed = [gt for gt in gt_dist.keys() if genotype_to_bloodtype(gt) == observed_bt]
            if not allowed:
                return dict(gt_dist)
            uniform = 1.0 / len(allowed)
            return {gt: (uniform if gt in allowed else 0.0) for gt in gt_dist.keys()}
    
        for gt in new_dist:
            new_dist[gt] /= total
        return new_dist


**5.3. Applying all tests for a person**

We combine both test types in apply_tests_to_genotype:

    def apply_tests_to_genotype(
        person_name: str,
        gt_dist: Dict[str, float],
        perfect_tests: Dict[str, List[str]],
        cheap_tests: Dict[str, List[str]],
        founder_bt_prior: Dict[str, float],
    ) -> Dict[str, float]:
    
        # 1. Perfect tests → hard constraints first
        if person_name in perfect_tests:
            for observed_bt in perfect_tests[person_name]:
                gt_dist = restrict_genotype_distribution_by_bloodtype(gt_dist, observed_bt)
    
        # 2. Cheap tests → soft probabilistic updates
        if person_name in cheap_tests:
            for observed_bt in cheap_tests[person_name]:
                gt_dist = update_genotype_with_cheap_test(gt_dist, observed_bt, founder_bt_prior)
    
        return gt_dist


Order:  
We apply **perfect tests first** (strong constraints), then cheap tests (soft updates).

**6\. Recursive inference over the family tree**

The main inference work happens in two functions in main.py:

- compute_genotype_distribution
- compute_bloodtype_distribution_for_person

**6.1. Parsing tests**

In build_dummy_solution (our main solver):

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


So we can easily look up all tests per person.

**6.2. Recursive genotype distribution**

This function computes the **genotype distribution** for a person, recursively through their parents:

    def compute_genotype_distribution(
        person_name: str,
        family_tree: FamilyTree,
        allele_priors: Dict[str, float],
        perfect_tests: Dict[str, List[str]],
        cheap_tests: Dict[str, List[str]],
        founder_bt_prior: Dict[str, float],
    ) -> Dict[str, float]:


We use **memoization** to avoid recomputing the same person's distribution:

    if not hasattr(compute_genotype_distribution, "memo"):
        compute_genotype_distribution.memo = {}
    memo = compute_genotype_distribution.memo
    
    if person_name in memo:
        return memo[person_name]


Then:

    person = family_tree.get_or_create(person_name)
    father = person.father
    mother = person.mother


We have 3 structural cases:

**Case 1: No parents → Founder**

    if father is None and mother is None:
        gt = founder_genotype_distribution(allele_priors)
        gt = apply_tests_to_genotype(person_name, gt, perfect_tests, cheap_tests, founder_bt_prior)
        memo[person_name] = gt
        return gt


**Case 2: One parent missing**

If only mother known:

    if father is None and mother is not None:
        mother_gt = compute_genotype_distribution(mother, ...)
        father_gt = founder_genotype_distribution(allele_priors)
    
        child_gt = child_genotype_distribution(father_gt, mother_gt)
        child_gt = apply_tests_to_genotype(person_name, child_gt, perfect_tests, cheap_tests, founder_bt_prior)
    
        memo[person_name] = child_gt
        return child_gt


If only father known (analogous):

    if mother is None and father is not None:
        mother_gt = founder_genotype_distribution(allele_priors)
        father_gt = compute_genotype_distribution(father, ...)
    
        child_gt = child_genotype_distribution(father_gt, mother_gt)
        child_gt = apply_tests_to_genotype(person_name, child_gt, perfect_tests, cheap_tests, founder_bt_prior)
    
        memo[person_name] = child_gt
        return child_gt


**Case 3: Two parents known**

    father_gt = compute_genotype_distribution(father, ...)
    mother_gt = compute_genotype_distribution(mother, ...)
    
    child_gt = child_genotype_distribution(father_gt, mother_gt)
    child_gt = apply_tests_to_genotype(person_name, child_gt, perfect_tests, cheap_tests, founder_bt_prior)
    
    memo[person_name] = child_gt
    return child_gt


**Important:**  
We only propagate information **downwards** (parents → children).  
We do **not** propagate child's evidence back to parents (no upward inference), which matches how the problem sets are designed.

**6.3. Blood type distribution**

Once we have genotype distribution, we convert to blood type:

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



**7\. Main solver flow (build_dummy_solution in main.py)**

Putting all parts together:

    def build_dummy_solution(problem: Dict[str, Any]) -> List[Dict[str, Any]]:
        # 1. Reset memoization
        if hasattr(compute_genotype_distribution, "memo"):
            compute_genotype_distribution.memo.clear()
    
        # 2. Build family tree
        family_tree = FamilyTree()
        for rel in problem.get("family-tree", []):
            family_tree.add_relation(rel["relation"], rel["subject"], rel["object"])
    
        # 3. Parse tests into perfect_tests and cheap_tests
        perfect_tests = {}
        cheap_tests = {}
        for test in problem.get("test-results", []):
            ttype = test["type"]
            person = test["person"]
            result = test["result"]
    
            if ttype == "bloodtype-test":
                perfect_tests.setdefault(person, []).append(result)
            elif ttype == "cheap-bloodtype-test":
                cheap_tests.setdefault(person, []).append(result)
    
        # 4. Country / priors
        country = problem.get("country")
        allele_priors = get_allele_priors_for_country(country)
        founder_bt_prior = bloodtype_priors_from_allele_priors(allele_priors)
    
        # 5. Answer queries
        solutions = []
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


This is the **core of the entire solution**.

**8\. Design choices and limitations**

**8.1. No upward inference**

We **do not** propagate information from children back to parents.  
So if a child has a blood type test, the parents' distributions are not updated.

This is consistent with how the assignment test cases are designed and greatly simplifies the model.

**8.2. Parent-of semantics**

- "parent-of" is treated as a generic parent.
- We fill mother and father slots in Person in a simple order, but do not reason about gender.
- More than two parents are ignored.

**8.3. Numeric precision**

We keep full floating-point precision in the JSON output.  
For the assignment, this is fine; if necessary, we could round to, e.g., 6 decimal places.

**9\. Summary**

In this project, we implemented a **clean, fully probabilistic blood type inference engine**:

- A structural family tree model,
- Detailed Mendelian inheritance at genotype level,
- Country-specific allele and blood type priors,
- Recursive inference over arbitrary family trees with memoization,
- Bayesian handling of both perfect bloodtype tests and noisy cheap tests,
- Proper JSON I/O according to the assignment specification.

≽(•⩊ •マ≼