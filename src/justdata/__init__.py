import warnings


# FutureWarning, unlike DeprecationWarning, is shown to end users by default.
warnings.warn(
    "justdata has been renamed to xylax and will receive no further releases. "
    "xylax 2 replaces the TensorFlow runtime with Grain and JAX and changes the API; "
    "see https://pypi.org/project/xylax/ to migrate.",
    FutureWarning,
    stacklevel=2,
)

__version__ = "1.8.0"

__all__ = ["__version__"]
