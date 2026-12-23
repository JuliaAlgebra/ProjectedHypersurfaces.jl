using Documenter
using ProjectedHypersurfaces

makedocs(
    sitename = "ProjectedHypersurfaces Documentation",
    modules = [ProjectedHypersurfaces],
    format = Documenter.HTML(edit_link = "main"),
    checkdocs = :exports,
    pages = ["Home" => "index.md", "Derivatives" => "derivatives.md"],
)

deploydocs(
    repo = "github.com/JuliaAlgebra/ProjectedHypersurfaces.jl.git",
)
