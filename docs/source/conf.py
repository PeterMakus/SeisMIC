# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import glob
import os
import shutil
import sys
sys.path.insert(0, os.path.abspath('../../src'))


# -- Project information -----------------------------------------------------

project = 'SeisMIC'
copyright = '2026, The SeisMIC development team.'
author = \
    'Peter Makus, Johanna Lehr, Christoph Sens-Schönfelder,' + \
    ' and the SeisMIC development Team'

# The full version, including alpha/beta/rc tags
release = '0.11.0'

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = ['sphinx.ext.autodoc',
              'sphinx.ext.viewcode',
              'sphinx.ext.githubpages',
              'sphinx.ext.napoleon',
              'sphinx.ext.autosummary',
              'sphinxcontrib.mermaid',
              'sphinx_copybutton',
              'myst_nb',
              ]

# -- Tutorial notebooks ------------------------------------------------------
# The example notebooks in ``examples/`` are the single source of truth for
# the tutorials. They are copied into the docs source tree at build time and
# rendered by myst-nb from their stored outputs, i.e., they are never executed
# during the docs build (they download data and run long computations).
# Rerun and save a notebook with its outputs to update the rendered tutorial.
_here = os.path.dirname(os.path.abspath(__file__))
_nb_src = os.path.abspath(os.path.join(_here, '..', '..', 'examples'))
_nb_dst = os.path.join(_here, 'modules', 'tutorials')
for _nb in glob.glob(os.path.join(_nb_src, '*.ipynb')):
    shutil.copy2(_nb, _nb_dst)

nb_execution_mode = 'off'
myst_enable_extensions = ['dollarmath', 'amsmath']


# --------------------------------
# Sphinx Gallery config
# sphinx_gallery_conf = {
#     # path to your example scripts
#     'examples_dirs': ['../../examples/'],
#     # path to where to save gallery generated output
#     'gallery_dirs': ["examples"],
#     # Checks matplotlib for figure creation
#     'image_scrapers': ('matplotlib'),
#     # Which files to include
#     'filename_pattern': r"tutorial\.py",
#     # ignore
#     'ignore_pattern': r'\.py',
# }

# ---------------------------------

# autosummary_generate = True

# For docstring __init__ documentation
autoclass_content = 'both'

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']


# -- Autodoc options ---------------------------------------------------------
autodoc_default_options = {
    # 'members': 'var1, var2',
    'member-order': 'bysource',
    'undoc-members': True,
    'exclude-members': '__init__',
}

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = 'pydata_sphinx_theme'  # 'sphinx_rtd_theme'

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']


html_title = ""
html_logo = "figures/logo/seismic_logo.svg"
html_favicon = "figures/logo/favicon.ico"


html_context = {
    # "github_url": "https://github.com", # or your GitHub Enterprise
    "github_user": 'PeterMakus',
    "github_repo": 'SeisMIC',
    "github_version": "main",
    "doc_path": "docs",
}

html_theme_options = {
    "github_url": "https://github.com/PeterMakus/SeisMIC",
    "logo": {
        "image_light": "figures/logo/seismic_logo.svg",
        "image_dark": "figures/logo/seismic_logo_dark.svg",
        "alt_text": "SeisMIC",
    },
    "use_edit_page_button": False,
    # "show_toc_level": 1,
    "collapse_navigation": True,
    "navigation_depth": 3,
    # "navbar_align": "left",

}
