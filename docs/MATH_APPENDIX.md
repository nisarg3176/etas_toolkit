# Mathematical Appendix

Notation: events indexed by `i, j`; times `t_i` (days); epicentral distance
`r_ij`; magnitudes `m_i`; reference magnitude `m_ref = m_c`; observation window
`[0, T]` and spatial region `R`.

## A. Conditional intensity

```
lambda(t, x, y) = mu u(x, y) + sum_{t_i < t} kappa(m_i) g(t - t_i) f(r_i; m_i)
```

## B. Normalised kernels

**Productivity.** `kappa(m) = K exp(alpha (m - m_ref))`.

**Temporal.** For `p > 1`,
```
g(t) = (p - 1) c^(p-1) (t + c)^(-p),   t >= 0
G(t) = 1 - (c / (t + c))^(p-1)
```
`g` integrates to one over `[0, inf)`. Inverse transform: for `U ~ Uniform(0,1)`,
```
t = c [ (1 - U)^(-1/(p-1)) - 1 ].
```

**Spatial.** With `sigma(m) = D exp(gamma (m - m_ref))` and `q > 1`,
```
f(r; m) = (q - 1) / (pi sigma) (1 + r^2 / sigma)^(-q)
```
Integrating in polar coordinates, `int_0^inf f(r) 2 pi r dr = 1`. Radial inverse
transform: with `U ~ Uniform(0,1)`,
```
r = sqrt( sigma [ (1 - U)^(-1/(q-1)) - 1 ] ),
```
and a uniformly random azimuth gives the Cartesian offset.

**Magnitude (Gutenberg-Richter).** With `beta = b ln 10`,
```
pdf(m)      = beta exp(-beta (m - m_c)),         m >= m_c
survival(m) = exp(-beta (m - m_c))
```

## C. Branching ratio

The expected number of direct offspring averaged over the GR magnitude
distribution is, for `alpha < beta` and no truncation,
```
n = K beta / (beta - alpha).
```
With an upper truncation `m_max` the magnitude integral is replaced by
`beta (e^{(alpha - beta) Dm} - 1) / (alpha - beta)` with `Dm = m_max - m_ref`.
The process is subcritical (clusters finite a.s.) iff `n < 1`.

## D. Compensator (expected count)

```
Lambda = mu_total T + sum_i kappa(m_i) G_i,    G_i = G(T - t_i)
```
The background term uses that `u` integrates to one over space; the triggering
term uses that `f` integrates to one over the plane (edge effects neglected) and
`G_i` is the temporal window fraction.

## E. Observed-data log-likelihood

```
log L = sum_j log lambda_j - Lambda
```

## F. EM updates

**E-step.**
```
rho_ij = kappa(m_i) g(t_j - t_i) f(r_ij; m_i) / lambda_j
phi_j  = mu u_j / lambda_j
```
with the identity `phi_j + sum_{i: t_i < t_j} rho_ij = 1`.

**M-step.**
```
mu_total = (sum_j phi_j) / T
K        = (sum_{i<j} rho_ij) / (sum_i e^{alpha (m_i - m_ref)} G_i)
```
and `(alpha, c, p, D, gamma, q)` maximise the Q-function
```
Q = sum_{i<j} rho_ij [ log kappa(m_i) + log g(t_j - t_i) + log f(r_ij; m_i) ]
    - sum_i kappa(m_i) G_i
```
subject to `p > 1`, `q > 1`, `c > 0`, `D > 0`, `alpha >= 0`, `gamma >= 0`.

## G. Time-rescaling residuals

If the model is correct, `tau_k = Lambda(t_k)` are the points of a unit-rate
Poisson process, so the inter-event differences `tau_k - tau_{k-1}` are i.i.d.
`Exponential(1)`. A Kolmogorov-Smirnov test against `Exp(1)` provides a global
goodness-of-fit check.
