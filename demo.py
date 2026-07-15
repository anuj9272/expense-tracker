import importlib

# List of libraries to check
libraries = [
    "numpy",
    "pandas",
    "matplotlib",
    "seaborn",
    "scipy",
    "sklearn",
    "opencv_python",   # pip name
    "cv2",             # import name
    "PIL",             # Pillow
    "tensorflow",
    "torch",
    "torchvision",
    "keras",
    "nltk",
    "spacy",
    "gensim",
    "xgboost",
    "lightgbm",
    "plotly",
    "sympy",
    "requests",
    "beautifulsoup4",  # pip name
    "bs4",             # import name
    "flask",
    "django",
    "jupyter",
    "notebook",
    "openpyxl",
    "xlrd",
    "xlsxwriter"
]

print("=" * 50)
print("Checking Installed Python Libraries")
print("=" * 50)

for lib in libraries:
    # Handle packages whose import name differs from pip name
    import_name = {
        "opencv_python": "cv2",
        "beautifulsoup4": "bs4"
    }.get(lib, lib)

    try:
        module = importlib.import_module(import_name)
        version = getattr(module, "__version__", "Version Unknown")
        print(f"[OK]      {lib:<20} Installed ({version})")
    except ImportError:
        print(f"[MISSING] {lib:<20} NOT Installed")