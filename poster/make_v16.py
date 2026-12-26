"""Write versions/v16.tex with contribution labels. Run from the repository root."""
from make_v15 import v15


if __name__ == "__main__":
    v15(attribution=True)
