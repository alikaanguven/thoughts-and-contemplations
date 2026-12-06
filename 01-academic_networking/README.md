<img src="./horizon.png" alt="Why networking matters in academia" width="50%">

## CV score model

Let $X_i$ be the random variable for candidate $i$’s CV score. Its observed value is $x_i$. Let $\theta_i$ denote the candidate’s ability.

Assume that, for a given ability, the CV score follows a Gaussian distribution. Its mean is $\theta_i$. Its standard deviation is one.

```math
X_i\mid\theta_i\sim\mathcal N(\theta_i,1),
\qquad i\in\{A,B\}.
```

This is our CV score model.

The observed scores are $x_A=0.7$ and $x_B=1.5$. To obtain the likelihood, we fix each observed score and vary $\theta_i$.

```math
L_i(x_i\mid\theta_i)
=\frac{1}{\sqrt{2\pi}}
\exp\left[-\frac{(x_i-\theta_i)^2}{2}\right].
```

## Priors and posteriors

Candidate A has a Gaussian prior centred at $0.7$ with a standard deviation of $0.2$. Candidate B has a flat prior.

```math
\theta_A\sim\mathcal N(0.7,0.2^2),
\qquad
\pi_B(\theta_B)\propto 1.
```

We apply Bayes’ rule to each candidate separately. The constant in B’s flat prior cancels when we normalise the posterior.

```math
p_i(\theta_i\mid x_i)
=\frac{L_i(x_i\mid\theta_i)\,\pi_i(\theta_i)}
{\int_{-\infty}^{\infty}L_i(x_i\mid t)\,\pi_i(t)\,\mathrm dt}.
```

The resulting posteriors are

```math
\theta_A\mid x_A\sim\mathcal N\left(0.7,\frac{1}{26}\right),
\qquad
\theta_B\mid x_B\sim\mathcal N(1.5,1).
```

The second argument of $\mathcal N$ is the variance.

## Probability of falling below the ability cutoff

We use zero as the reference level on our ability scale. The probability of falling below zero is the area under the posterior density to its left.

```math
P(\theta_i<0\mid x_i)
=\int_{-\infty}^{0}p_i(\theta\mid x_i)\,\mathrm d\theta.
```

| Candidate | Probability of falling below zero |
|---|---:|
| A | 0.0179% |
| B | 6.68% |

B has the higher CV score and posterior mean. A has the lower probability of falling below the cutoff.
