from __future__ import annotations
from typing import Dict, Optional, List, Set


class Person:
    """
    Represents a single individual in the problem.
    We store only structural information here (parents, children).
    Bayesian variables (alleles, blood type probabilities)
    will come later.
    """

    def __init__(self, name: str):
        self.name: str = name
        self.mother: Optional[str] = None
        self.father: Optional[str] = None

        # Children are useful for inference checks later
        self.children: Set[str] = set()

    def __repr__(self) -> str:
        return (
            f"Person(name={self.name}, mother={self.mother}, "
            f"father={self.father}, children={list(self.children)})"
        )


class FamilyTree:
    """
    Stores all persons appearing in the family tree.
    Allows adding parent-child relationships according to the assignment.
    """

    def __init__(self):
        self.people: Dict[str, Person] = {}

    def get_or_create(self, name: str) -> Person:
        if name not in self.people:
            self.people[name] = Person(name)
        return self.people[name]

    def add_relation(self, relation: str, subject: str, obj: str) -> None:
        """
        relation: 'father-of' | 'mother-of' | 'parent-of'
        subject = parent
        obj = child
        """

        parent = self.get_or_create(subject)
        child = self.get_or_create(obj)

        if relation == "father-of":
            child.father = subject
            parent.children.add(obj)

        elif relation == "mother-of":
            child.mother = subject
            parent.children.add(obj)

        elif relation == "parent-of":
            # We do NOT try to guess whether parent is mother or father.
            # Assignment says we must *not* assume missing info.
            # We store it only as "parent", meaning this parent gives one allele.
            # We mark only children relation.
            parent.children.add(obj)

            # We save it as a "generic parent". Later:
            # - inheritance model will treat parent-of as a valid parent
            # - we must allow up to 2 parents maximum
            self._assign_generic_parent(child, subject)

        else:
            raise ValueError(f"Unknown relation type: {relation}")

    def _assign_generic_parent(self, child: Person, parent_name: str) -> None:
        """
        This handles 'parent-of' carefully:
        - If child has no mother → assign as mother.
        - Else if no father → assign as father.
        - Else → both mother/father already set → third parent → IGNORE (assignment says incomplete trees allowed)
        """

        if child.mother is None:
            child.mother = parent_name
        elif child.father is None:
            child.father = parent_name
        else:
            # Assignment says DO NOT assume hidden relationships.
            # A malformed case can occur → we ignore extra parents.
            pass

    def all_people(self) -> List[Person]:
        return list(self.people.values())
