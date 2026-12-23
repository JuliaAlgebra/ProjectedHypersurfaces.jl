# Numerical linear algebra for gradients and Hessians

The routing method needs first and second derivatives of the hidden polynomial ``h``
defining the hypersurface ``\mathcal H \subset \mathbb C^k``. This page explains how they
are computed from the pseudo-witness set, without knowing ``h``. The formulae are those of
[Breiding et al.](https://arxiv.org/abs/2601.04383), Theorem 3.9.

## The formulae

The incidence variety is given by a system ``F(p, y) = 0``, where ``p \in \mathbb C^k`` are
the coordinates of the projection and ``y \in \mathbb C^m`` the remaining variables. The
system has ``m + 1`` equations. Fix a generic direction ``b \in \mathbb C^k`` and set

```math
G(s, y, p, b) = F\bigl(p + \tfrac{1}{s}\, b,\; y\bigr).
```

For ``p \notin \mathcal H`` the equations ``G(s, y, p, b) = 0`` have ``\deg h`` solutions
``(s_j, y_j)``, one for each intersection point of ``\mathcal H`` with the line through
``p`` in direction ``b``. By the Implicit Function Theorem each of them is a function of
``(p, b)``, and

```math
\frac{\nabla h(p)}{h(p)} = -\sum_{j=1}^{\deg h} \nabla_b\, s_j(p,b),
\qquad
J_p\Bigl(\frac{\nabla h(p)}{h(p)}\Bigr) = -\sum_{j=1}^{\deg h} J_b\bigl(\nabla_p s_j(p,b)\bigr).
```

## The linear systems

Fix one solution and drop the index ``j``. Differentiating ``G = 0`` with respect to ``p``
and ``b`` gives

```math
J_{(s,y)}G \begin{pmatrix} J_p s \\ J_p y \end{pmatrix} + J_p G = 0,
\qquad
J_{(s,y)}G \begin{pmatrix} J_b s \\ J_b y \end{pmatrix} + J_b G = 0.
```

Both systems have the same matrix. Differentiating the first one again with respect to
``b_i`` gives

```math
J_{(s,y)}G \begin{pmatrix} \partial_{b_i}(J_p s) \\ \partial_{b_i}(J_p y) \end{pmatrix}
+ R^{(i)} = 0,
```

where ``R^{(i)}`` depends only on the first derivatives of ``s`` and ``y`` and on the second
derivatives of ``G``.

## One adjoint solve

We only need the derivatives of ``s``, that is, the first row of each solution. So instead
of solving these systems for all rows, solve once with the transposed matrix:

```math
\bigl(J_{(s,y)}G\bigr)^T \lambda = e_1.
```

Since ``\nabla_p s`` is obtained by applying the transpose of
``\begin{pmatrix} J_p s \\ J_p y \end{pmatrix}`` to ``e_1``, it follows that

```math
\nabla_p s = -(J_p G)^T \lambda,
\qquad
\nabla_b s = -(J_b G)^T \lambda,
\qquad
\partial_{b_i}(\nabla_p s) = -\bigl(R^{(i)}\bigr)^T \lambda.
```

The gradient therefore costs one linear solve per witness point. For the Hessian,
``R^{(i)}`` also contains ``J_p y``, so the first system still has to be solved for its
``k`` right-hand sides. The systems for the second derivatives do not have to be solved.

## What the package computes

The package tracks ``t = 1/s``, so that ``G(t, y, p) = F(p + t b, y)``. Then
``h(p) = C(b) \prod_j (-t_j)`` with a constant ``C(b)`` that does not depend on ``p``, and

```math
\frac{\nabla h(p)}{h(p)} = \sum_{j} \frac{\nabla_p t_j}{t_j},
\qquad
J_p\Bigl(\frac{\nabla h(p)}{h(p)}\Bigr) =
\sum_{j} \Bigl( \frac{\nabla^2_p t_j}{t_j} - \frac{\nabla_p t_j\, \nabla_p t_j^T}{t_j^2} \Bigr).
```

These are the formulae above: ``G`` depends on ``p`` and ``b`` only through ``p + b/s``,
so ``\nabla_b s = \nabla_p s / s``, and all derivatives with respect to ``b`` can be
expressed by derivatives with respect to ``p``.

Write ``x = (p + t b, y)`` for the point at which ``F`` is evaluated, and
``w = (t, y)``. For each witness point the steps are:

1. Evaluate the Jacobian of ``F`` at ``x`` and form ``J_w G``. Its first column is the
   derivative of ``F`` in direction ``b``, the others are the derivatives with respect to
   ``y``.
2. Compute an LU factorisation of ``J_w G`` and solve ``(J_w G)^T \lambda = e_1``. This
   gives ``\nabla_p t = -(J_p F)^T \lambda``, which is all the gradient needs.
3. For the Hessian, solve ``J_w G\, Z = -J_p F`` for ``Z = J_p w`` with the same
   factorisation. Its first row is ``\nabla_p t``.
4. Form the ``k`` tangent vectors ``v_c = \partial x / \partial p_c``, that is,
   ``(e_c + b\, \partial_c t,\; \partial_c y)``.
5. Then
   ```math
   \frac{\partial^2 t}{\partial p_r\, \partial p_c} = -\lambda^T\, D^2F(x)[v_r, v_c].
   ```

The second derivatives of ``F`` are never formed symbolically. The second order Taylor
coefficient of ``\varepsilon \mapsto F(x + \varepsilon v)`` equals
``\tfrac12 D^2F(x)[v, v]``, and mixed terms follow by polarisation:

```math
D^2F[v_r, v_c] = \tfrac12 \bigl( D^2F[v_r + v_c, v_r + v_c] - D^2F[v_r, v_r] - D^2F[v_c, v_c] \bigr).
```

The cost per witness point is one LU factorisation and one transposed solve. The Hessian
needs ``k`` further solves and ``k(k+1)/2`` evaluations of Taylor coefficients of ``F``.

The implementation is in `log_gradient!` and `log_gradient_and_hessian!` in
`src/hypersurfaces.jl`.
