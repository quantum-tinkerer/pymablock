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

# Non-Hermitian algorithm

This page describes the non-Hermitian extension of Pymablock's [main algorithm](algorithms.md).
Using it requires an extra flag:

```python
H_tilde, U, U_inv = block_diagonalize(..., hermitian=False)
```

Here the third returned series is the perturbative inverse of $U$.
This is because unlike in Hermitian block-diagonalization, the inverse transformation is not the adjoint of the forward transformation and we track it explicitly.

The overall structure is the same:

- split the Hamiltonian into selected and remaining parts,
- organize perturbation theory through multivariate Cauchy products,
- avoid unnecessary products by $H_0$,
- reduce each perturbative order to one Sylvester solve.

Throughout this page, we use the notation from [the main algorithm page](algorithms.md).


## Problem statement

We seek a perturbative similarity transform

:::{math}
:label: nh:setup
\tilde{\mathcal{H}} = \mathcal{U}^{-1}\mathcal{H}\mathcal{U},
\qquad
\tilde{\mathcal{H}}_{R}=0,
\qquad
\mathcal{U}^{-1}\mathcal{U}=1,
:::

with

:::{math}
:label: nh:H_split
\mathcal{H}=\mathcal{H}_S+\mathcal{H}'_R,
\qquad
\mathcal{H}_S \equiv H_0+\mathcal{H}'_S.
:::

Here $S$ denotes the selected part and $R$ the remainder to eliminate, exactly as in [the main algorithm](algorithms.md).
Since $\mathcal{U}^{-1}\neq \mathcal{U}^{\dagger}$ in general, the left and right eigenvectors need not coincide.

## Variables and gauge

Like in the Hermitian case, we separate the transformation into identity at zeroth order and a correction, which allows us to define recurrence relations through Cauchy products.
We first introduce $\mathcal{U}'$ as the correction of the transformation $\mathcal{U}$ and $\mathcal{G}$ as the correction of its inverse $\mathcal{U}^{-1}$:

:::{math}
:label: nh:UG_def
\mathcal{U}=1+\mathcal{U}',
\qquad
\mathcal{U}^{-1}=1+\mathcal{G},
\qquad
\mathcal{U}'_0=\mathcal{G}_0=0.
:::

We once again separate the terms that enter $\mathcal{U}$ and $\mathcal{U}^{-1}$ with the same sign from those that enter with opposite signs:

:::{math}
:label: nh:UG_from_WV
\mathcal{U}=1+\mathcal{W}+\mathcal{V},
\qquad
\mathcal{U}^{-1}=1+\mathcal{W}-\mathcal{V}.
:::

In the Hermitian case, this split gives the Hermitian and anti-Hermitian parts of $\mathcal{U}'$. In the non-Hermitian setting, $\mathcal{W}$ and $\mathcal{V}$ are only auxiliary series and need not have those symmetries.

The inverse constraint $\mathcal{U}^{-1}\mathcal{U}=1$ then gives

:::{math}
:label: nh:W_rec
\mathcal{W}=-\frac{1}{2}\mathcal{G}\mathcal{U}'.
:::

Because both series start at first order, Eq. {eq}`nh:W_rec` determines $\mathcal{W}$ from lower orders.

The least-action principle, which in the Hermitian case fixes the non-uniqueness of $\mathcal{U}$ by minimizing $\|\mathcal{U}-1\|$, is not available in the non-Hermitian setting because there is no canonical norm. We therefore fix the gauge by the pragmatic choice:

:::{math}
:label: nh:Vgauge
\mathcal{V}_S=0.
:::

This choice is simple, sparse, and close to the Hermitian construction.

::::{admonition} Equivalence to the Hermitian algorithm
:class: dropdown info
If $\mathcal{H}$ is Hermitian and $\mathcal{U}^{-1}=\mathcal{U}^{\dagger}$, then

:::{math}
:label: nh:herm_limit_assumption
\mathcal{G}=\mathcal{U}'^{\dagger},
:::

Substituting $\mathcal{G}=\mathcal{U}'^{\dagger}$ into Eq. {eq}`nh:UG_from_WV` gives the Hermitian and anti-Hermitian parts of $\mathcal{U}'$:

:::{math}
:label: nh:WV_def
\mathcal{W}=\frac{\mathcal{U}'^{\dagger}+\mathcal{U}'}{2},
\qquad
\mathcal{V}=\frac{\mathcal{U}'-\mathcal{U}'^{\dagger}}{2},
\qquad
\mathcal{W}^{\dagger}=\mathcal{W},
\qquad
\mathcal{V}^{\dagger}=-\mathcal{V},
:::

Equation {eq}`nh:W_rec` becomes

:::{math}
:label: nh:herm_limit_W
\mathcal{W}=-\frac{1}{2}\mathcal{U}'^{\dagger}\mathcal{U}',
:::

The gauge condition becomes

:::{math}
:label: nh:herm_limit_V
\mathcal{V}_S=0.
:::

This is the Hermitian parameterization, together with the same gauge choice and selected-part recurrence.
::::

## Derivation

As in [the main algorithm](algorithms.md), we use that $\tilde{\mathcal{H}}$ only differs from $\mathcal{H}_S$ by a selected correction $\mathcal{D}$:

:::{math}
:label: nh:D_def
\tilde{\mathcal{H}} = \mathcal{H}_S + \mathcal{D}, \qquad \mathcal{D}_R = 0.
:::

In the Hermitian case, taking the Hermitian part of $\mathcal{H}\mathcal{U} = \mathcal{U}\tilde{\mathcal{H}}$ removes the products of $\mathcal{W}$ and $\mathcal{H}_S$.
Here we combine this relation with its counterpart for the inverse transformation, $\mathcal{U}^{-1}\mathcal{H} = \tilde{\mathcal{H}}\mathcal{U}^{-1}$.
Substituting Eqs. {eq}`nh:H_split`, {eq}`nh:UG_def`, and {eq}`nh:D_def` gives

:::{math}
:label: nh:commutators
\begin{aligned}
[\mathcal{U}', \mathcal{H}_S] + \mathcal{D} &= \mathcal{H}'_R + \mathcal{H}'_R\mathcal{U}' - \mathcal{U}'\mathcal{D}, \\
[\mathcal{H}_S, \mathcal{G}] + \mathcal{D} &= \mathcal{H}'_R + \mathcal{G}\mathcal{H}'_R - \mathcal{D}\mathcal{G}.
\end{aligned}
:::

Because $\mathcal{U}' = \mathcal{W} + \mathcal{V}$ and $\mathcal{G} = \mathcal{W} - \mathcal{V}$, the commutators with $\mathcal{W}$ enter the two relations with opposite signs, while the commutators with $\mathcal{V}$ enter with the same sign.
The average of the two relations is therefore free of $\mathcal{W}\mathcal{H}_S$ and $\mathcal{H}_S\mathcal{W}$:

:::{math}
:label: nh:average
[\mathcal{V}, \mathcal{H}_S] + \mathcal{D} = \mathcal{H}'_R + \mathcal{X},
\qquad
\mathcal{X} \equiv \frac{1}{2}\left(
\mathcal{H}'_R\mathcal{U}' + \mathcal{G}\mathcal{H}'_R - \mathcal{U}'\mathcal{D} - \mathcal{D}\mathcal{G}
\right).
:::

If $\mathcal{H}$ is Hermitian, then $\mathcal{G} = \mathcal{U}'^\dagger$, the two relations are Hermitian conjugates of each other, and Eq. {eq}`nh:average` is the Hermitian part of either of them.

::::{admonition} Why is the average sufficient?
:class: dropdown info
We need to confirm that a solution of Eq. {eq}`nh:average` satisfies both relations in Eq. {eq}`nh:commutators`.
For that we consider their residuals

:::{math}
:label: nh:residuals
\mathcal{R}_1 = \mathcal{H}\mathcal{U} - \mathcal{U}(\mathcal{H}_S + \mathcal{D}),
\qquad
\mathcal{R}_2 = \mathcal{U}^{-1}\mathcal{H} - (\mathcal{H}_S + \mathcal{D})\,\mathcal{U}^{-1}.
:::

Equation {eq}`nh:average` ensures that $\mathcal{R}_1 = -\mathcal{R}_2$.
On the other hand, $\mathcal{U}^{-1}\mathcal{R}_1 = \mathcal{U}^{-1}\mathcal{H}\mathcal{U} - \mathcal{H}_S - \mathcal{D} = \mathcal{R}_2\,\mathcal{U}$.
Because $U_0 = 1$, the nonzero terms of the lowest total order in this relation satisfy $R_{1,\mathbf{n}} = R_{2,\mathbf{n}}$, and therefore both residuals vanish.
::::

The gauge condition {eq}`nh:Vgauge` implies $[\mathcal{V}, H_0]_S = 0$, so the selected part of Eq. {eq}`nh:average` determines the correction to the Hamiltonian:

:::{math}
:label: nh:D_rec
\mathcal{D} = \left(\mathcal{X} - [\mathcal{V}, \mathcal{H}'_S]\right)_S.
:::

The remaining part is a Sylvester equation for $\mathcal{V}$:

:::{math}
:label: nh:Sylvester_V
[\mathcal{V}, H_0] = \left(\mathcal{H}'_R + \mathcal{X} - [\mathcal{V}, \mathcal{H}'_S]\right)_R.
:::

## Closed recurrence

At order $\mathbf{n}$, the implementation evaluates the following recurrence:

:::{math}
:label: nh:closed_recs
\begin{aligned}
\mathcal{W} &= -\frac{1}{2}\mathcal{G}\mathcal{U}', \\
\mathcal{X} &= \frac{1}{2}\left(
\mathcal{H}'_R\mathcal{U}' + \mathcal{G}\mathcal{H}'_R - \mathcal{U}'\mathcal{D} - \mathcal{D}\mathcal{G}
\right), \\
[\mathcal{V}, H_0] &= \left(\mathcal{H}'_R + \mathcal{X} - [\mathcal{V}, \mathcal{H}'_S]\right)_R, \\
\mathcal{D} &= \left(\mathcal{X} - [\mathcal{V}, \mathcal{H}'_S]\right)_S, \\
\mathcal{U}' &= \mathcal{W} + \mathcal{V}, \qquad
\mathcal{G} = \mathcal{W} - \mathcal{V}, \\
\tilde{\mathcal{H}} &= \mathcal{H}_S + \mathcal{D}.
\end{aligned}
:::

The third line is the only Sylvester solve and the only place where $H_0$ enters.
All products are Cauchy products between series that start at first order, so their order $\mathbf{n}$ depends only on lower orders.
Compared to the Hermitian algorithm, $\mathcal{G}$ and $\mathcal{U}'$ are not related by conjugation, and therefore the implementation computes $\mathcal{G}\mathcal{H}'_R$, $\mathcal{D}\mathcal{G}$, and $\mathcal{H}'_S\mathcal{V}$ as separate products.

## Implicit mode

The [Hermitian implicit construction](algorithms.md) assumes that the explicit subspace is described by one orthonormal basis $\Psi_E$.
The missing block is then represented by the orthogonal complement

:::{math}
:label: nh:implicit_herm_projector
Q = 1 - \Psi_E \Psi_E^\dagger.
:::

For a genuinely non-Hermitian $H_0$, we instead use biorthogonal right and left bases:

:::{math}
:label: nh:implicit_biorth_basis
R_E,\;L_E,
\qquad
L_E^\dagger R_E = 1,
:::

The columns of $R_E$ span the explicit subspace, and the columns of $L_E$ span its dual.
The projector onto this subspace and its complement are

:::{math}
:label: nh:implicit_oblique_projector
P_E = R_E L_E^\dagger,
\qquad
Q = 1 - R_E L_E^\dagger.
:::

In general this projector is oblique rather than orthogonal, so it is not self-adjoint.
The block projections become

:::{math}
:label: nh:implicit_block_projections
H_{ij} = L_i^\dagger H R_j,
\qquad
H_{iQ} = L_i^\dagger H Q,
\qquad
H_{Qi} = Q H R_i,
\qquad
H_{QQ} = Q H Q.
:::

The Sylvester equations keep the same structure as in the Hermitian implicit derivation, but they use this oblique $Q$ and the explicit energies

:::{math}
:label: nh:implicit_biorth_energies
L_i^\dagger H_0 R_i.
:::

So the direct implicit solver needs the same two ingredients:

- right subspace bases to define the retained states,
- left dual bases to define the projection and the complementary block.
