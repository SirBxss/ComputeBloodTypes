from __future__ import annotations
from typing import Dict, Optional


# Countries known from the assignment sheet.
# Probabilities are in [0,1].
_COUNTRY_ALLELE_PRIORS: Dict[str, Dict[str, float]] = {
    "North Wumponia": {"A": 0.50, "B": 0.15, "O": 0.35},
    "South Wumponia": {"A": 0.15, "B": 0.55, "O": 0.30},
}


def get_allele_priors_for_country(country: Optional[str]) -> Dict[str, float]:
    """
    Return P(A), P(B), P(O) for the given country.

    - If country is explicitly "North Wumponia" or "South Wumponia", use those.
    - If country is missing or "Unknown", we follow the sheet's idea:
      each country is equally likely -> mixture of both.
      So we average the priors of the known countries.
    """
    if country in _COUNTRY_ALLELE_PRIORS:
        return _COUNTRY_ALLELE_PRIORS[country]

    # Country missing or unknown: average over all known countries
    # (this matches "every country is equally likely" from the sheet).
    n = len(_COUNTRY_ALLELE_PRIORS)
    pA = sum(v["A"] for v in _COUNTRY_ALLELE_PRIORS.values()) / n
    pB = sum(v["B"] for v in _COUNTRY_ALLELE_PRIORS.values()) / n
    pO = sum(v["O"] for v in _COUNTRY_ALLELE_PRIORS.values()) / n

    return {"A": pA, "B": pB, "O": pO}


def bloodtype_priors_from_allele_priors(allele_priors: Dict[str, float]) -> Dict[str, float]:
    """
    Given allele priors P(A), P(B), P(O) and assuming two independent alleles,
    compute the prior probabilities for ABO blood types.

    Genotypes:
      - AA, AO, OA -> blood type A
      - BB, BO, OB -> blood type B
      - AB, BA     -> blood type AB
      - OO         -> blood type O
    """
    pA = allele_priors["A"]
    pB = allele_priors["B"]
    pO = allele_priors["O"]

    # Genotype probabilities (ordered pair, independent draws)
    # P(OO)
    p_OO = pO * pO

    # Blood type A: AA, AO, OA
    p_AA = pA * pA
    p_AO = pA * pO
    p_OA = pO * pA
    p_A = p_AA + p_AO + p_OA

    # Blood type B: BB, BO, OB
    p_BB = pB * pB
    p_BO = pB * pO
    p_OB = pO * pB
    p_B = p_BB + p_BO + p_OB

    # Blood type AB: AB, BA
    p_AB = pA * pB + pB * pA

    # For sanity: they should sum to 1 (up to floating point errors)
    total = p_OO + p_A + p_B + p_AB
    if not (0.999 <= total <= 1.001):
        # In a more robust solution, you might renormalize or raise,
        # but here we just print a warning.
        # (You can turn this into an assert during development.)
        print(f"[WARN] Blood type priors sum to {total}, expected ~1.0")

    return {
        "O": p_OO,
        "A": p_A,
        "B": p_B,
        "AB": p_AB,
    }
