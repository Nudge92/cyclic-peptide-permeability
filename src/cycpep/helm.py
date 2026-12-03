"""HELM parsing: where the ring actually is.

ARCHITECTURE.md asks M2 to "preserve linkage information where possible". The
`Sequence` column alone cannot do that, because it is a flat list of monomer
symbols with no mark where the macrocycle closes. The `HELM` column can: every
one of the 8,466 source rows is a single chain with exactly one extra bond, in
one of three patterns.

    PEPTIDE1{[dL].[dL].L.[dL].P.Y}$PEPTIDE1,PEPTIDE1,1:R1-6:R2$$$

    R1-R2   head-to-tail  5,528 rows   the whole chain is the ring
    R1-R3   N-term to a side chain   1,412 rows
    R3-R2   side chain to C-term     1,526 rows

The ring is the contiguous monomer span between the two bonded positions;
anything outside it is a tail. **This reading is confirmed against an independent
column**: the span computed here equals `Monomer_Length_in_Main_Chain` for
8,466/8,466 rows (`tests/test_helm.py` re-checks it on the cohort).

Why it matters beyond bookkeeping: cyclic rotation augmentation is only valid
where the starting monomer is arbitrary. For a head-to-tail circle it is. For the
2,264 lariats in the cohort it is not -- they have a tail hanging off one ring
position, so that position is a canonical anchor and rotating the flat token list
would teach the model a symmetry the molecule does not have.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass

#: ...,<i>:<Ri>-<j>:<Rj>  in the connection section
_CONN = re.compile(r",(\d+):(R\d+|\?)-(\d+):(R\d+|\?)")
#: monomer tokens inside the braces: bare (A) or bracketed ([Me_Bmt(E)])
_TOKEN = re.compile(r"\[([^\]]+)\]|([A-Za-z0-9*])")


@dataclass(frozen=True)
class HelmPeptide:
    symbols: tuple[str, ...]    # monomer symbols in chain order, 1-based positions
    ring_lo: int                # first monomer of the ring (1-based, inclusive)
    ring_hi: int                # last monomer of the ring (1-based, inclusive)
    pattern: str                # "R1-R2" | "R1-R3" | "R3-R2"

    @property
    def n(self) -> int:
        return len(self.symbols)

    @property
    def ring_size(self) -> int:
        return self.ring_hi - self.ring_lo + 1

    @property
    def is_head_to_tail(self) -> bool:
        """True when the ring is the entire chain closed N-term to C-term.

        Only these may be rotated freely.
        """
        return self.pattern == "R1-R2" and self.ring_size == self.n

    @property
    def in_ring(self) -> tuple[bool, ...]:
        return tuple(self.ring_lo <= i + 1 <= self.ring_hi for i in range(self.n))

    @property
    def n_tail(self) -> int:
        return self.n - self.ring_size


def parse_helm(helm: str, sequence: str | list[str] | None = None) -> HelmPeptide:
    """Parse one HELM string. ``sequence`` (the CSV column) is used when given,
    because it is the authoritative symbol list; HELM is then used for topology
    only, and the two are checked against each other.
    """
    if not isinstance(helm, str) or "$" not in helm or "{" not in helm:
        raise ValueError(f"not a HELM string: {helm!r}")
    body, conn = helm.split("$", 1)[0], helm.split("$")[1]
    inner = body[body.index("{") + 1: body.rindex("}")]

    if isinstance(sequence, str):
        symbols = ast.literal_eval(sequence)
    elif sequence is not None:
        symbols = list(sequence)
    else:
        symbols = [a or b for a, b in _TOKEN.findall(inner)]
    symbols = tuple(str(s) for s in symbols)

    helm_symbols = [a or b for a, b in _TOKEN.findall(inner)]
    if len(helm_symbols) != len(symbols):
        raise ValueError(
            f"HELM has {len(helm_symbols)} monomers but Sequence has {len(symbols)}"
        )

    m = _CONN.search(conn)
    if m is None:
        raise ValueError(f"no parsable connection in {helm!r}")
    i, ri, j, rj = int(m.group(1)), m.group(2), int(m.group(3)), m.group(4)
    if not (1 <= i <= len(symbols) and 1 <= j <= len(symbols)):
        raise ValueError(f"connection {i}-{j} outside 1..{len(symbols)}")
    lo, hi = min(i, j), max(i, j)
    pattern = f"{ri}-{rj}" if i <= j else f"{rj}-{ri}"
    return HelmPeptide(symbols, lo, hi, pattern)


def ring_tokens(p: HelmPeptide) -> list[str]:
    return list(p.symbols[p.ring_lo - 1: p.ring_hi])


def tail_tokens(p: HelmPeptide) -> list[str]:
    """Tail monomers, N-terminal ones first, in chain order."""
    return list(p.symbols[: p.ring_lo - 1]) + list(p.symbols[p.ring_hi:])


def rotations(p: HelmPeptide) -> list[list[str]]:
    """Every valid ordering of the ring under the molecule's own symmetry.

    Head-to-tail circles: all ``ring_size`` rotations, because no monomer is
    distinguished. Lariats: one ordering only -- the tail anchors the ring, so the
    source's chain order is canonical and rotating it would be a lie about the
    molecule.
    """
    ring = ring_tokens(p)
    if not p.is_head_to_tail:
        return [ring]
    return [ring[k:] + ring[:k] for k in range(len(ring))]


def canonical_rotation(p: HelmPeptide) -> list[str]:
    """A deterministic rotation, for reproducible evaluation of a single pass.

    Lexicographically smallest rotation for head-to-tail circles, so that two
    source rows describing the same macrocycle with different traversal start
    points -- which the database does contain -- tokenise identically.
    """
    rots = rotations(p)
    return min(rots, key=lambda r: tuple(r)) if p.is_head_to_tail else rots[0]
