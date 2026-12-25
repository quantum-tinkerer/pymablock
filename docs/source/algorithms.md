---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.14.4
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---
# The algorithm

## Problem formulation

In the simplest setting, Pymablock finds a series of the unitary transformation $\mathcal{U}$ (we use calligraphic letters to denote series) that block-diagonalizes the Hamiltonian

:::{math}
:label: hamiltonian
\mathcal{H} = H_0 + \mathcal{H}',\quad H_0 = \begin{pmatrix}
H_0^{AA} & 0\\
0 & H_0^{BB}
\end{pmatrix},
:::

with $\mathcal{H}' = \mathcal{H}'_{S} + \mathcal{H}'_{R}$ containing an arbitrary number and orders of perturbations with block-diagonal components $\mathcal{H}'_{S}$ and block-offdiagonal components $\mathcal{H}'_{R}$, respectively.
Pymablock's algorithm, however, does not just work with $2 \times 2$ block matrices: it can perturbatively cancel any set of offdiagonal elements of $\mathcal{H}$.
For that we define the *selected* part of an operator (subscript $S$) as the subset of its matrix elements that we want to keep, and the *remaining* part (subscript $R$) as the rest.
For example, selected and remaining parts may look like this:

```{code-cell} ipython3
:tags: [remove-input]

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

np.random.seed(0)
N = 16
H_1 = np.random.randn(N, N)
H_1 += H_1.T
# Take a square root of the absolute value to make the elements bigger
H_1 = np.sqrt(np.abs(H_1)) * np.sign(H_1)

smiley_binary = np.array(
    [
        [1, 1, 0, 0, 0, 1, 1],
        [1, 1, 0, 0, 0, 1, 1],
        [0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 1],
        [0, 1, 1, 1, 1, 1, 0],
    ],
    dtype=bool,
)

mask = np.zeros((N, N), dtype=bool)
mask[1:smiley_binary.shape[0] + 1, -smiley_binary.shape[1] - 1:-1] = smiley_binary
mask[[3, 5, 12], [4, 3, 14]] = True
mask = ~(mask | mask.T)
np.fill_diagonal(mask, False)
fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(9, 3))
ax0.imshow(H_1, cmap='seismic', norm=TwoSlopeNorm(vcenter=0), origin='upper')
ax0.set_title('$H$')
ax1.imshow(H_1 * ~mask, cmap='seismic', norm=TwoSlopeNorm(vcenter=0), origin='upper')
ax1.set_title('$H_S$')
ax2.imshow(H_1 * mask, cmap='seismic', norm=TwoSlopeNorm(vcenter=0), origin='upper')
ax2.set_title('$H_R$')
for ax in (ax0, ax1, ax2):
    ax.axis('off')
```

As another generalization compared to the simplest case, the series here may be multivariate, and they represent sums of the form

$$
\mathcal{A} = \sum_{n_1=0}^\infty \sum_{n_2=0}^\infty \cdots \sum_{n_k=0}^\infty \lambda_1^{n_1} \lambda_2^{n_2} \cdots \lambda_k^{n_k} A_{n_1, n_2, \ldots, n_k},
$$

where $\lambda_i$ are the perturbation parameters and $A_{n_1, n_2, \ldots, n_k}$ are linear operators.

The problem statement, therefore, is finding $\mathcal{U}$ and $\tilde{\mathcal{H}}$ such that:

:::{math}
:label: eq:problem_definition
\tilde{\mathcal{H}} = \mathcal{U}^\dagger \mathcal{H} \mathcal{U},\quad \tilde{\mathcal{H}}_{R} = 0,\quad \mathcal{U}^\dagger \mathcal{U} = 1,
:::

where series multiply according to the [Cauchy product](https://en.wikipedia.org/wiki/Cauchy_product):

$$
\mathcal{C} = \mathcal{A}\mathcal{B} \Leftrightarrow C_\mathbf{n} = \sum_{\mathbf{m} + \mathbf{p} = \mathbf{n}} A_\mathbf{m} B_\mathbf{p}.
$$

:::{admonition} Computational complexity of the Cauchy product
:class: dropdown info
The Cauchy product is the most expensive operation in perturbation theory, because it involves a large number of multiplications between potentially large matrices, so let us discuss its complexity.
Evaluating $\mathbf{n}$-th order of $\mathcal{C}=\mathcal{AB}$ requires $\sim\prod_i n_i = N$ multiplications of the series elements.
A direct computation of all the possible index combinations in a product between three series $\mathcal{A}\mathcal{B}\mathcal{C}$ would have a higher cost $\sim N^2$, however if we use associativity of the product and compute this as $(\mathcal{A}\mathcal{B})\mathcal{C}$, then the scaling of the cost stays $\sim N$.
:::

## How to solve the problem?

There are many ways to solve this problem that give identical expressions for $\mathcal{U}$ and $\tilde{\mathcal{H}}$.
We are searching for a procedure that satisfies three additional constraints:

- It has the same complexity scaling as a Cauchy product.
- It does not require multiplications by $H_0$.
  This is because in perturbation theory, $n$-th order corrections to $\tilde{\mathcal{H}}$ carry $n$ energy denominators $1/(E_i - E_j)$ (see [here](https://en.wikipedia.org/wiki/Perturbation_theory_(quantum_mechanics)#Time-independent_perturbation_theory)).
  Therefore, any additional multiplications by $H_0$ must cancel with additional energy denominators.
  Multiplying by $H_0$ is therefore unnecessary work, and it gives longer intermediate expressions.
- It requires only one Cauchy product by $\mathcal{H}_{S}$, the selected part of $\mathcal{H}$.
  By considering $\mathcal{H}_{R}=0$, we observe that $\mathcal{H}_{S}$ must at least enter $\tilde{\mathcal{H}}$ as an
  added term, without any products.
  Moreover, because $\mathcal{U}$ depends on the entire Hamiltonian, there must be at least one Cauchy product by $\mathcal{H}'_{S}$.
  This lower bound turns out to be possible to achieve.

The goal of our algorithm is thus to be efficient and to produce compact results that do not require further simplifications.

## Our solution

To find $\mathcal{U}$, let us separate it into an identity and $\mathcal{U}' =
\mathcal{W} + \mathcal{V}$:

:::{math}
:label: U
\mathcal{U} = 1 + \mathcal{U}' = 1 + \mathcal{W} + \mathcal{V},\quad \mathcal{W}^\dagger = \mathcal{W},\quad \mathcal{V}^\dagger = -\mathcal{V}.
:::

First, we use the unitarity condition $\mathcal{U}^\dagger \mathcal{U} = 1$ by substituting $\mathcal{U}'$ into it
and obtain

:::{math}
:label: W
\toggle{
  \mathcal{W} = \texttip{\color{red}{\ldots}}{click to expand} = -\frac{1}{2}
  \mathcal{U}'^\dagger \mathcal{U}'.
}{
  \begin{align}
    \mathcal{W} &= \frac{1}{2}(\mathcal{U}'^\dagger + \mathcal{U}') \\
      &= \frac{1}{2} \Big[(1 + \mathcal{U}'^\dagger)(1+\mathcal{U}') - 1 - \mathcal{U}'^\dagger \mathcal{U}' \Big] \\
      &= -\frac{1}{2} \mathcal{U}'^\dagger \mathcal{U}'.
  \end{align}
}
\endtoggle
:::

Because $\mathcal{U}'$ has no $0$-th order term, $(\mathcal{U}'^\dagger \mathcal{U}')_\mathbf{n}$ does not depend on the $\mathbf{n}$-th order of $\mathcal{U}'$ nor $\mathcal{W}$.
More generally, a Cauchy product $\mathcal{A}\mathcal{B}$ where $\mathcal{A}$ and $\mathcal{B}$ have no $0$-th order terms depends on $\mathcal{A}_1, \ldots, \mathcal{A}_{n-1}$ and $\mathcal{B}_1, \ldots, \mathcal{B}_{n-1}$.
This allows us to use Cauchy products to define recurrence relations, which we apply throughout the algorithm.
Therefore, we compute $\mathcal{W}$ as a Cauchy product of $\mathcal{U}'$ with itself.
*This recurrence relation is the first secret ingredient of Pymablock✨*

:::{admonition} Choosing the right definition for $\mathcal{W}$
:class: dropdown info

Using the definition of $\mathcal{W}$ as the Hermitian part of $\mathcal{U}'$, and the unitarity condition:

$$
\begin{align}
2\mathcal{W}
= \mathcal{U}' + \mathcal{U}'^\dagger
= -\mathcal{U}'^\dagger \mathcal{U}'
= -\mathcal{W}^2 + \mathcal{V}^2.
\end{align}
$$

we see that we could alternatively define $\mathcal{W}$ as a Taylor series in $\mathcal{V}$:

$$
\mathcal{W} = \sqrt{1 + \mathcal{V}^2} - 1 \equiv f(\mathcal{V}) \equiv \sum_n a_n \mathcal{V}^{2n},
$$

however the scaling of this definition is worse than that of a Cauchy product because we need to compute a Taylor expansion of a series:

$$
f(\mathcal{A}) = \sum_{n=0}^\infty a_n \mathcal{A}^n.
$$

A direct computation of all possible products of terms would require $\sim \exp N$ multiplications.
We improve on this by defining a new series as $\mathcal{A}^{n+1} = \mathcal{A}\mathcal{A}^{n}$ and reusing the previously computed results, which brings these costs down to $\sim N^2$—still worse than a cost of a single Cauchy product.
Using the Taylor expansion approach is therefore both more complicated and more computationally expensive than the recurrent definition in {eq}`W`.
:::

To compute $\mathcal{U}'$ we also need to find $\mathcal{V}$, which is defined by the requirement $\tilde{\mathcal{H}}_{R} = 0$.
Additionally, we constrain $\mathcal{V}$ to have no selected part: $\mathcal{V}_{S} = 0$, so that its norm and the norm of $\mathcal{U}'$ are minimal.
This choice is known as the [least action principle](https://doi.org/10.1088/0305-4470/22/13/035) and is equivalent to the Schrieffer-Wolff transformation in the $2\times 2$ block case.

:::{admonition} Equivalence to Schrieffer-Wolff transformation
:class: dropdown info
Both the Pymablock algorithm applied to a $2\times 2$ block matrix and the Schrieffer-Wolff transformation find a unitary transformation $\mathcal{U}$ such that $\tilde{\mathcal{H}}^{AB}=0$.
They are therefore equivalent up to a gauge choice in each subspace, $A$ and $B$.
We establish the equivalence between the two by demonstrating that this gauge choice is the same for both algorithms.

The Schrieffer-Wolff transformation uses $\mathcal{U} = \exp \mathcal{S}$, where $\mathcal{S} = -\mathcal{S}^\dagger$ and $\mathcal{S}^{AA} = \mathcal{S}^{BB} = 0$.

The series $\exp\mathcal{S}$ contains all possible products of $S_n$ of all lengths with fractional prefactors.
For every term $S_{k_1}S_{k_2}\cdots S_{k_n}$, there is a corresponding term $S_{k_n}S_{k_{n-1}}\cdots S_{k_1}$ with the same prefactor.
If the number of $S_{k_n}$ is even, then both terms are block-diagonal since each $S_n$ is block off-diagonal.
Because $S_n$ are anti-Hermitian, the two terms are Hermitian conjugates of each other, and therefore their sum is Hermitian.
On the other hand, if the number of $S_{k_n}$ is odd, then the two terms are block off-diagonal and their sum is anti-Hermitian by the same reasoning.

Therefore, just like in our algorithm, the diagonal blocks of $\exp S$ are Hermitian, while off-diagonal blocks are anti-Hermitian.
Schrieffer-Wolff transformation produces a unique answer and satisfies the same diagonalization requirements as our algorithm, which means that the two are equivalent.
:::

To find $\mathcal{V}$, we use that $\tilde{\mathcal{H}}$ has no remaining part, so that it only differs from $\mathcal{H}_{S}$ by a selected correction $\mathcal{D}$:

:::{math}
:label: D
\tilde{\mathcal{H}} = \mathcal{H}_{S} + \mathcal{D}, \quad \mathcal{D}_{R} = 0, \quad \mathcal{D}^\dagger = \mathcal{D}.
:::

Instead of expanding $\tilde{\mathcal{H}} = \mathcal{U}^\dagger \mathcal{H} \mathcal{U}$, which contains products of three series, we multiply it by $\mathcal{U}$ from the left and expand $\mathcal{H}\mathcal{U} = \mathcal{U}\tilde{\mathcal{H}}$.
Substituting $\mathcal{U} = 1 + \mathcal{U}'$ and $\mathcal{H} = \mathcal{H}_{S} + \mathcal{H}'_{R}$ gives

:::{math}
:label: commutator
[\mathcal{U}', \mathcal{H}_{S}] + \mathcal{D} = \mathcal{H}'_{R} + \mathcal{X}, \quad
\mathcal{X} \equiv \mathcal{H}'_{R}\mathcal{U}' - \mathcal{U}'\mathcal{D}.
:::

The Cauchy products in $\mathcal{X}$ are between series without $0$-th order terms, and therefore $\mathcal{X}_\mathbf{n}$ only depends on the lower orders of $\mathcal{U}'$ and $\mathcal{D}$.
Moreover, $\mathcal{D}$ only has a selected part, which makes the product $\mathcal{U}'\mathcal{D}$ cheaper than a product of two full matrices.

The left hand side of Eq. {eq}`commutator` still multiplies $\mathcal{H}_{S}$ by both $\mathcal{W}$ and $\mathcal{V}$.
We eliminate the products with $\mathcal{W}$ by observing that a commutator of two Hermitian operators is anti-Hermitian, while a commutator of an anti-Hermitian and a Hermitian operator is Hermitian:

$$
[\mathcal{W}, \mathcal{H}_{S}]^\dagger = -[\mathcal{W}, \mathcal{H}_{S}], \quad
[\mathcal{V}, \mathcal{H}_{S}]^\dagger = [\mathcal{V}, \mathcal{H}_{S}].
$$

The Hermitian part of Eq. {eq}`commutator` is therefore free of $\mathcal{W}\mathcal{H}_{S}$:

:::{math}
:label: hermitian_part
[\mathcal{V}, \mathcal{H}_{S}] + \mathcal{D} = \mathcal{H}'_{R} + \frac{1}{2}(\mathcal{X} + \mathcal{X}^\dagger).
:::

*This is our second secret ingredient✨*

:::{admonition} Why is the Hermitian part sufficient?
:class: dropdown info

We need to confirm that a solution of Eq. {eq}`hermitian_part` also satisfies the anti-Hermitian part of Eq. {eq}`commutator`.
For that we consider the residual

$$
\mathcal{R} = \mathcal{H}\mathcal{U} - \mathcal{U}(\mathcal{H}_{S} + \mathcal{D}),
$$

which is the difference between the right and the left hand sides of Eq. {eq}`commutator`.
Equation {eq}`hermitian_part` ensures that $\mathcal{R}^\dagger = -\mathcal{R}$.
On the other hand, because $\mathcal{U}$ is unitary by Eq. {eq}`W`, $\mathcal{U}^\dagger \mathcal{R} = \mathcal{U}^\dagger \mathcal{H}\mathcal{U} - \mathcal{H}_{S} - \mathcal{D}$ is Hermitian, so that

$$
\mathcal{U}^\dagger \mathcal{R} = \mathcal{R}^\dagger \mathcal{U} = -\mathcal{R}\,\mathcal{U}.
$$

If $R_\mathbf{n}$ is a nonzero term of $\mathcal{R}$ of the lowest total order, then the $\mathbf{n}$-th order of this relation is $R_\mathbf{n} = -R_\mathbf{n}$, because $U_0 = 1$.
Therefore, all terms of $\mathcal{R}$ vanish.
:::

Equation {eq}`hermitian_part` determines both $\mathcal{D}$ and $\mathcal{V}$.
To separate them, we use that $\mathcal{V}$ only has a remaining part, and therefore so does $[\mathcal{V}, H_0]$.
The selected part of Eq. {eq}`hermitian_part` is then an explicit expression for $\mathcal{D}$:

:::{math}
:label: D_S
\mathcal{D} = \Big[\frac{1}{2}(\mathcal{X} + \mathcal{X}^\dagger) - [\mathcal{V}, \mathcal{H}'_{S}]\Big]_{S}.
:::

The term $[\mathcal{V}, \mathcal{H}'_{S}]_{S}$ vanishes if $\mathcal{A}_{S}$ corresponds to a block-diagonal matrix.
The remaining part of Eq. {eq}`hermitian_part` is an equation for $\mathcal{V}$:

:::{math}
:label: sylvester
[\mathcal{V}, H_0] = \Big[\mathcal{H}'_{R} + \frac{1}{2}(\mathcal{X} + \mathcal{X}^\dagger) - [\mathcal{V}, \mathcal{H}'_{S}]\Big]_{R}.
:::

*This is our last secret ingredient✨*

Equation {eq}`sylvester` is a [Sylvester's equation](https://en.wikipedia.org/wiki/Sylvester_equation), which we only need to solve once for every new order.
Because $\mathcal{V}$ is anti-Hermitian, $[\mathcal{V}, \mathcal{H}'_{S}] = \mathcal{V}\mathcal{H}'_{S} + \textrm{h.c.}$, where $\textrm{h.c.}$ is the Hermitian conjugate.
Therefore $\mathcal{V}\mathcal{H}'_{S}$ is the only product by $\mathcal{H}'_{S}$ in the algorithm.
In the eigenbasis of $H_0$, the solution of Sylvester's equation is $V_{\mathbf{n}, ij} = Y_{\mathbf{n}, ij}/(E_j - E_i)$, where $\mathcal{Y}$ is the right hand side of Eq. {eq}`sylvester` and $E_i$ are the eigenvalues of $H_0$.
However, even if the eigenbasis of $H_0$ is not available, there are efficient algorithms to solve Sylvester's equation, see [below](#implicit).

## Actual algorithm

We now have the complete algorithm:

1. Define series $\mathcal{U}' = \mathcal{W} + \mathcal{V}$ and $\mathcal{D}$, and make use of their block structure and Hermiticity.
2. To define the Hermitian part of $\mathcal{U}'$, use $\mathcal{W} = -\mathcal{U}'^\dagger\mathcal{U}'/2$.
3. Compute $\mathcal{X} = \mathcal{H}'_{R}\mathcal{U}' - \mathcal{U}'\mathcal{D}$.
4. To find the anti-Hermitian part of $\mathcal{U}'$, solve Sylvester's equation {eq}`sylvester`.
5. Compute the selected correction $\mathcal{D}$ using Eq. {eq}`D_S`.
6. Compute the effective Hamiltonian as $\tilde{\mathcal{H}} = \mathcal{H}_{S} + \mathcal{D}$.

:::{admonition} Extra optimization: $2\times 2$ block diagonalization
:class: dropdown info

If $\mathcal{A}_{S}$ is the block-diagonal part of a $2\times 2$ block matrix, then $\mathcal{W}$ is block-diagonal, as we showed when comparing with the Schrieffer-Wolff transformation.
Then $[\mathcal{W}, \mathcal{H}_{S}]_{R} = 0$, and the remaining part of $\mathcal{X}$ is Hermitian.
We therefore replace $(\mathcal{X} + \mathcal{X}^\dagger)_{R}/2$ with $\mathcal{X}_{R}$ and only compute one of its offdiagonal blocks:

$$
\mathcal{X}^{BA} = \mathcal{H}'^{BA}\mathcal{W}^{AA} - \mathcal{V}^{BA}\mathcal{D}^{AA}.
$$

The other quantities required for $\tilde{\mathcal{H}}^{AA}$ are

$$
\begin{gather*}
\mathcal{X}^{AA} = \mathcal{H}'^{AB}\mathcal{V}^{BA} - \mathcal{W}^{AA}\mathcal{D}^{AA}, \quad
\mathcal{D}^{AA} = \frac{1}{2}(\mathcal{X}^{AA} + \textrm{h.c.}),\\
\mathcal{W}^{AA} = -\frac{1}{2}\left[(\mathcal{W}^{AA})^2 + (\mathcal{V}^{BA})^\dagger\mathcal{V}^{BA}\right].
\end{gather*}
$$

These relations contain neither $\mathcal{W}^{BB}$ nor $\mathcal{D}^{BB}$, and the only $BB$ block that enters the calculation of $\tilde{\mathcal{H}}^{AA}$ is that of the original Hamiltonian.
:::

:::{admonition} Does the cost depend on the requested block?
:class: dropdown info

In a $2\times 2$ block diagonalization, yes.
Computing both $\tilde{\mathcal{H}}^{AA}$ and $\tilde{\mathcal{H}}^{BB}$ requires $\mathcal{V}^{BA}$, which we obtain from $\mathcal{X}^{BA}$, and therefore from $\mathcal{W}^{AA}$ and $\mathcal{D}^{AA}$.
Computing $\tilde{\mathcal{H}}^{BB}$ additionally requires $\mathcal{W}^{BB}$ and $\mathcal{D}^{BB}$, whose products involve $BB$ blocks.
For a perturbation that is linear in a single parameter, computing only the 8-th order takes 62 matrix products for $\tilde{\mathcal{H}}^{AA}$, 86 for $\tilde{\mathcal{H}}^{BB}$, and 92 for both.
The difference in run time is larger if $B$ is larger than $A$, and therefore the smaller block, or the only block of interest, should come first.

With three or more mutually coupled blocks, the effective Hamiltonian of every block depends on $\mathcal{U}'$ and $\mathcal{D}$ in all blocks.
For three such blocks, the 8-th order takes 434 products for any one of $\tilde{\mathcal{H}}^{AA}$, $\tilde{\mathcal{H}}^{BB}$, and $\tilde{\mathcal{H}}^{CC}$, and 480 for all three.
The order of the blocks then does not matter, and requesting a single block saves little.
:::

(implicit)=
## How to use Pymablock on large numerical Hamiltonians?

Solving Sylvester's equation and computing the matrix products are the most expensive steps of the algorithms for large Hamiltonians.
Pymablock can efficiently construct an effective Hamiltonian of a small subspace even when the full Hamiltonian is a sparse matrix that is too costly to diagonalize.
It does so by avoiding forming a matrix representation of operators in the implicit subspace—the one without known eigenvectors, and by utilizing the sparsity of the Hamiltonian to compute the Green's function.
To do so, Pymablock uses either a direct sparse solver for the Green's function or the [KPM method](https://doi.org/10.1103/RevModPhys.78.275). The direct solver prefers [MUMPS](https://mumps-solver.org/) via the [python-mumps](https://gitlab.kwant-project.org/kwant/python-mumps/) wrapper when available and otherwise falls back to SciPy's SuperLU implementation; in our experience, MUMPS is typically more performant.

This approach was originally introduced in [this work](https://doi.org/10.48550/arXiv.1909.09649).

::::{admonition} Implementation details
:class: dropdown info
We use the matrix $\Psi_E$ of the known eigenvectors of the explicit subspace to rewrite the Hamiltonian as

:::{math}
\mathcal{H} \to \begin{pmatrix}
\Psi_E^\dagger \mathcal{H} \Psi_E & \Psi_E^\dagger \mathcal{H} P_I \\
P_I \mathcal{H} \Psi_E & P_I \mathcal{H} P_I
\end{pmatrix},
:::

where $P_I = 1 - \Psi_E \Psi_E^\dagger$ is the projector onto the implicit subspace.
This Hamiltonian is larger in size than the original one because the implicit block has additional eigenvectors with zero eigenvalue corresponding to the explicit subspace.
This, however, allows to preserve the sparsity structure of the Hamiltonian by applying $P_I$ and $\mathcal{H}$ separately.
Additionally, applying $P_I$ is efficient because $\Psi_E$ is a low rank matrix.
We then perform perturbation theory of the rewritten $\mathcal{H}$.

To solve the Sylvester's equation for the modified Hamiltonian, we write it for every row of $V_{\mathbf{n}}^{EI}$ separately:

:::{math}
V_{\mathbf{n}, ij}^{EI} (E_i - H_0) = Y_{\mathbf{n}, j}
:::

This equation is well defined even though $E_i - H_0$ is not invertible, since $Y_{\mathbf{n}}$ has no components in the explicit subspace.

Pymablock implements the corresponding pseudoinverse by projecting out the known kernel and constraining variables where the explicit eigenvectors have large weight.
When several known explicit eigenvectors share the same energy $E_i$, we collect them in the columns of $\Phi_i$.
We define $A_i = E_i - H_0$ and $y = Y_{\mathbf{n}, j}$.
The corresponding projector is:

:::{math}
P_i = 1 - \Phi_i \Phi_i^\dagger.
:::

The pivot rows $p_i$ come from a pivoted QR factorization of $\Phi_i^\dagger$, which selects variables where these eigenvectors are largest.
We replace the corresponding rows of $A_i^\dagger$ by unit rows and solve:

:::{math}
\tilde A_i^\dagger z = P_i y^\dagger, \qquad z_p = 0 \text{ for } p \in p_i,
\qquad V_{\mathbf{n}, ij}^{EI} = (P_i z)^\dagger.
:::

Here $\tilde A_i^\dagger$ is the constrained matrix.
::::
