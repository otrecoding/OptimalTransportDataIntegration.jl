# Experiment plots

The box plots show overall accuracy by method and scenario, with 1.5-IQR
whiskers and outliers hidden. Ratio uses the original integer division of `nA`
by `nB`; sample-size labels come from the data. Discrete covariate-shift
labels 1–4 correspond to the four `pB` settings on the
[numerical experiments](simulations.md#Covariate-shift-assumption) page.
The conditional-distribution experiment currently generates scenario 1 only.

The parameter heatmaps show the mean overall accuracy for each pair of
parameters, and the script prints the three highest means. The newer
between-bases search is plotted separately from legacy search files and
requires equal `reg_m1` and `reg_m2` and a single method/weight setting per
scenario. The marginal-relaxation plot shows mean overall accuracy against
`reg_m`, one line per `mB` in continuous scenario 1. These are simulation
summaries, not independent validation or automatic parameter selection.

```@eval
using Base64
using Markdown

dir = get(ENV, "OTDI_PLOT_DIR", "")
if isempty(dir)
    Markdown.parse("No plot directory was supplied for this documentation build.")
else
    isdir(dir) || error("OTDI_PLOT_DIR is not a directory: $dir")
    files = sort(filter(f -> occursin(r"^[a-z0-9_]+\.png$", f), readdir(dir)))
    isempty(files) && error("OTDI_PLOT_DIR contains no generated PNGs: $dir")
    Markdown.parse(join([
        "### $(replace(file[1:end-4], '_' => ' '))\n\n" *
        "![$(replace(file[1:end-4], '_' => ' '))]" *
        "(data:image/png;base64,$(base64encode(read(joinpath(dir, file)))))"
        for file in files
    ], "\n\n"))
end
```
