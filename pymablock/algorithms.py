# type: ignore
"""Algorithms definitions."""
# ruff: noqa: F821, D103, F841, E999, F811, F632, F401

# The functions in this module are not usable directly. Their contents is used to
# specify the algorithms, as parsed by `pymablock.algorithm_parsing.parse_algorithm`.
# Check the documentation of that module for the DSL specification.


def main():
    # The algorithm implements two optional optimizations:
    # - two_block_optimized: if True, the algorithm assumes that the Hamiltonian
    #   has a 2x2 block structure and offdiagonal blocks are eliminated. This
    #   corresponds to the Schrieffer-Wolff transformation.
    # - commuting_blocks: a list of booleans indicating whether multiplying a
    #   diagonal matrix by an offdiagonal within that block gives an
    #   offdiagonal matrix. This property is broken in the context of selective
    #   diagonalization.
    with "H'_diag":
        start = 0
        if diagonal:
            "H"

    with "H'_offdiag":
        start = 0
        if offdiagonal:
            "H"

    # The offdiagonal part of [V, H_diag].
    #
    # This is a separate series because its evaluation removes the diagonal part in
    # selective diagonalization, so that it never reaches solve_sylvester.
    #
    # With two blocks the offdiagonal part of X is hermitian, and it is sufficient to
    # query one of its blocks. Because the antihermitian V only computes its upper
    # blocks, using the adjoint queries the lower block of X. This is optimal for H_AA,
    # which then does not depend on the BB blocks of W and D. We choose it over H_BB
    # because we follow the convention that H_AA is more important.
    with "Y":
        start = 0
        if offdiagonal:
            "H'_offdiag" + ("X".adj if two_block_optimized else ("X" + "X".adj) / 2)

    with "V":
        start = 0
        antihermitian
        if offdiagonal:
            -solve_sylvester("Y" - "V @ H'_diag" - "V @ H'_diag".adj)

    with "W":
        start = 0
        hermitian
        if diagonal:
            "U'† @ U'" / -2
        if offdiagonal:
            zero if two_block_optimized else "U'† @ U'" / -2

    with "U'":
        start = 0
        "W" + "V"

    with "U":
        start = 1
        "U'"

    with "U'†":
        "W" - "V"

    with "U†":
        start = 1
        "U'†"

    with "X":
        start = 0
        "H'_offdiag @ U'" - "U' @ D"

    # The correction to the diagonal part of the Hamiltonian, H_tilde - H_diag.
    with "D":
        start = 0
        if diagonal:
            ("X" + "X".adj) / 2
        if diagonal:
            zero if commuting_blocks[index[0]] else -"V @ H'_diag" - "V @ H'_diag".adj

    with "H_tilde":
        start = "H_0"
        if diagonal:
            "H'_diag" + "D"

    with "U'† @ U'":
        hermitian

    with "H'_offdiag @ U'":
        pass

    with "U' @ D":
        pass

    with "V @ H'_diag":
        pass

    return "H_tilde", "U", "U†"


def nonhermitian():
    with "H'_diag":
        start = 0
        if diagonal:
            "H"

    with "H'_offdiag":
        start = 0
        if offdiagonal:
            "H"

    # The offdiagonal part of [V, H_diag]. Like in the hermitian algorithm, this is a
    # separate series so that the diagonal part never reaches solve_sylvester.
    with "Y":
        start = 0
        if offdiagonal:
            "H'_offdiag" + "X"

    with "V":
        start = 0
        if offdiagonal:
            -solve_sylvester("Y" - "V @ H'_diag" + "H'_diag @ V")

    with "W":
        start = 0
        "U_inv' @ U'" / -2

    with "U'":
        start = 0
        "W" + "V"

    with "U_inv'":
        start = 0
        "W" - "V"

    with "U":
        start = 1
        "U'"

    with "U†":
        start = 1
        "U_inv'"

    with "X":
        start = 0
        ("H'_offdiag @ U'" + "U_inv' @ H'_offdiag" - "U' @ D" - "D @ U_inv'") / 2

    # The correction to the diagonal part of the Hamiltonian, H_tilde - H_diag.
    with "D":
        start = 0
        if diagonal:
            "X" - "V @ H'_diag" + "H'_diag @ V"

    with "H_tilde":
        start = "H_0"
        if diagonal:
            "H'_diag" + "D"

    with "U_inv' @ U'":
        pass

    with "H'_offdiag @ U'":
        pass

    with "U_inv' @ H'_offdiag":
        pass

    with "U' @ D":
        pass

    with "D @ U_inv'":
        pass

    with "V @ H'_diag":
        pass

    with "H'_diag @ V":
        pass

    return "H_tilde", "U", "U†"
