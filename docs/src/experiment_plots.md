# Experiment plots

The box plots show overall accuracy by method and scenario, with 1.5-IQR
whiskers and outliers hidden. Ratio uses the original integer division of `nA`
by `nB`; sample-size labels come from the data. Discrete covariate-shift
labels 1–4 correspond to the four `pB` settings on the
[numerical experiments](simulations.md#Covariate-shift-assumption) page.
The conditional-distribution experiment currently generates scenario 1 only.

```@eval
using Base64
using Markdown

