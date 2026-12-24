"""Publication-quality figure and LaTeX table generators."""

from .figures import generate_all_figures
from .latex_tables import generate_all_latex_tables

__all__ = ["generate_all_figures", "generate_all_latex_tables"]
