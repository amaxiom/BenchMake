from .BenchMake import BenchMake

# The class shares its name with the submodule, so the attribute
# benchmake.BenchMake is the class. Both of these work:
#     from benchmake import BenchMake
#     from benchmake.BenchMake import BenchMake
__version__ = "1.1.3"
__all__ = ["BenchMake", "__version__"]
