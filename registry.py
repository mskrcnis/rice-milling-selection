"""The retrospectively selected reporting set; no training imports."""

PROGRAMS = ("Uruguay", "Arkansas", "Mississippi", "Missouri", "Louisiana")
SEEDS = (17, 29, 43)
JOINT = ("Fixed-half", "Global", "Uncentered")
BENCHMARKS = ("Mean", "MLP", "Extra trees", "Random forest", "HGB squared", "TabM", "RealMLP", "xRFM")
METHODS = JOINT + BENCHMARKS
TOLERANCE = 1e-9
EXPECTED = dict(zip(METHODS, (
    6.342478366, 6.346590144, 6.948288342, 6.731027153,
    6.758346988, 6.957856808, 7.193617909, 7.037860428,
    6.881104131, 7.068360113, 7.355513009,
)))
SOURCE_MAX_YEAR = dict(zip(PROGRAMS, (2016, 2025, 2022, 2024, 2023)))
TARGET_MIN_YEAR = dict(zip(PROGRAMS, (2017, 2017, 2019, 2024, 2023)))
TARGET_COUNTS = dict(zip(PROGRAMS, ((188, 7568), (62, 1611), (25, 874), (8, 192), (29, 999))))
SOURCE_COUNTS = {**TARGET_COUNTS, "Uruguay": (727, 26855)}
