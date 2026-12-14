# Embedding-landscape demos

Interactive pages that show how a learner's image space (embedding) is shaped by the
statistics of children's play: how often each object appears (Zipf frequencies) and which
objects appear together (a small-world co-occurrence graph).

## Demos (`demos/`)

Open any page in a web browser. No server or install is needed.

| Page | What it shows |
|---|---|
| `embedding_explainer.html` | Toy 2D explainer: objects as valleys in an energy landscape |
| `embedding_explainer_3d.html` | The same explainer in 3D |
| `landscape_drops.html` | "Water drops": test images settling into the valleys of trained learners |
| `training_landscape.html` | How the landscape changes during training, Uniform vs Zipf + small-world |
| `logit_shuffle_results.html` | Result bars: rare-object accuracy, in context vs alone |
| `candidates_comparison.html` | Comparison of learner and graph candidates |

## Scripts (`scripts/`)

The Python scripts that built the pages, with their HTML templates. Each `build_*.py` script
reads the finished training runs, fills the matching `*_template.html`, and writes the page.

| Script | Builds |
|---|---|
| `landscape_analysis.py`, `landscape_figures.py`, `landscape_drops_template.html` | landscape measures and `landscape_drops.html` |
| `build_training_landscape_page.py`, `training_landscape_template.html` | `training_landscape.html` |
| `build_logit_shuffle_page.py`, `logit_shuffle_results_template.html` | `logit_shuffle_results.html` |
| `build_candidates_page.py`, `candidates_template.html` | `candidates_comparison.html` |

The two explainer pages are self-contained (their toy model is written in the page itself).

**The scripts do not run on their own.** They need the experiment's training code and its
finished runs, which are not part of this repository.
