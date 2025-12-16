from __future__ import annotations
from typing import Dict, Tuple


# ---------------------------------------------------------
# 1. All possible genotypes (allele pairs)
# Order matters here ("AO" and "OA") because inheritance depends on allele positions.
# ---------------------------------------------------------
GENOTYPES = [
    "AA", "AB", "AO",
    "BA", "BB", "BO",
    "OA", "OB", "OO",
]


# ---------------------------------------------------------
# 2. Convert genotype → blood type
# ---------------------------------------------------------
def genotype_to_bloodtype(gt: str) -> str:
    """
    Mapping based on assignment rules:
      - AA, AO, OA -> A
      - BB, BO, OB -> B
      - AB, BA     -> AB
      - OO         -> O
    """
    if gt == "OO":
        return "O"
    if gt in ("AA", "AO", "OA"):
        return "A"
    if gt in ("BB", "BO", "OB"):
        return "B"
    if gt in ("AB", "BA"):
        return "AB"
    raise ValueError(f"Unknown genotype: {gt}")


# ---------------------------------------------------------
# 3. Founders: genotype distribution from allele priors
# P(genotype XY) = P(X) * P(Y)
# ---------------------------------------------------------
def founder_genotype_distribution(allele_priors: Dict[str, float]) -> Dict[str, float]:
    pA = allele_priors["A"]
    pB = allele_priors["B"]
    pO = allele_priors["O"]

    dist = {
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
    return dist


# ---------------------------------------------------------
# 4. P(child allele = X | parent genotype)
# Each parent gives one allele at random: 0.5 chance allele1, 0.5 chance allele2.
# ---------------------------------------------------------
def prob_child_gets_allele_from_parent(parent_gt: str, allele: str) -> float:
    """
    Probability that the child receives a specific allele (A/B/O)
    from this parent.
    """
    a1 = parent_gt[0]
    a2 = parent_gt[1]
    return (0.5 if a1 == allele else 0.0) + (0.5 if a2 == allele else 0.0)


# ---------------------------------------------------------
# 5. Compute child genotype distribution from parent distributions
# P(child_gt) = sum over all parent_gt combinations:
#        P(father_gt) * P(mother_gt)
#        * P(child allele1 | father_gt)
#        * P(child allele2 | mother_gt)
# ---------------------------------------------------------
def child_genotype_distribution(
    father_dist: Dict[str, float],
    mother_dist: Dict[str, float],
) -> Dict[str, float]:

    child_dist = {gt: 0.0 for gt in GENOTYPES}

    for fgt, pf in father_dist.items():
        for mgt, pm in mother_dist.items():

            # Probability father gives allele X
            for f_allele in ["A", "B", "O"]:
                p_f = prob_child_gets_allele_from_parent(fgt, f_allele)

                if p_f == 0.0:
                    continue

                # Probability mother gives allele Y
                for m_allele in ["A", "B", "O"]:
                    p_m = prob_child_gets_allele_from_parent(mgt, m_allele)

                    if p_m == 0.0:
                        continue

                    child_gt = f_allele + m_allele  # genotype of child
                    child_dist[child_gt] += pf * pm * p_f * p_m

    return child_dist


# ---------------------------------------------------------
# 6. Convert genotype distribution → bloodtype distribution
# ---------------------------------------------------------
def genotype_dist_to_bloodtype_dist(gt_dist: Dict[str, float]) -> Dict[str, float]:
    bt_dist = {"O": 0.0, "A": 0.0, "B": 0.0, "AB": 0.0}

    for gt, p in gt_dist.items():
        bt = genotype_to_bloodtype(gt)
        bt_dist[bt] += p

    return bt_dist


def restrict_genotype_distribution_by_bloodtype(
    gt_dist: Dict[str, float],
    observed_bt: str
) -> Dict[str, float]:
    """
    Apply evidence of a perfect bloodtype test.
    Incompatible genotypes → probability 0, then renormalize.
    """
    allowed = [gt for gt in GENOTYPES if genotype_to_bloodtype(gt) == observed_bt]

    new_dist = {gt: (gt_dist.get(gt, 0.0) if gt in allowed else 0.0) for gt in GENOTYPES}
    total = sum(new_dist.values())
    if total == 0.0:
        # Fallback: uniform over allowed genotypes
        if not allowed:
            return dict(gt_dist)
        uniform = 1.0 / len(allowed)
        return {gt: (uniform if gt in allowed else 0.0) for gt in GENOTYPES}

    for gt in new_dist:
        new_dist[gt] /= total

    return new_dist

