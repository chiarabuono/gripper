# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'Gripper'
copyright = '2026, Chiara Buono'
author = 'Chiara Buono'
release = '1.0'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = []

templates_path = ['_templates']
exclude_patterns = []



# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

# html_theme = 'alabaster'
html_static_path = ['_static']

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

extensions = [
    "sphinx.ext.autodoc",       # docstrings -> API pages
    "sphinx.ext.napoleon",      # Google/NumPy style docstrings
    "sphinx.ext.viewcode",      # links to the source code
    "myst_parser",              # Markdown support
]
myst_enable_extensions = ["dollarmath", "amsmath"]   # $...$ and $$...$$ formulas

html_theme = "furo"

# libraries that are not needed to read the docstrings
autodoc_mock_imports = ["mujoco", "cv2", "mediapipe", "numpy"]
napoleon_use_ivar = True

add_module_names = False                  # "ik_step(...)" instead of "scripts.control.ik.ik_step(...)"
toc_object_entries_show_parents = "hide"  # same in the sidebar table of contents