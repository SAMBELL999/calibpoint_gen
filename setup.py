from setuptools import setup, find_packages

setup(
    name="calibpoints_gen",
    version="0.1.0",
    description="Robot kinematics calibration observability analysis tool",
    author="Rokae",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21.0",
        "scipy>=1.7.0",
        "roboticstoolbox-python>=1.0.0",
        "spatialmath-python>=0.10.0",
        "pyvista>=0.38.0",
        "pyyaml>=6.0",
    ],
    extras_require={
        "dev": ["pytest>=7.0.0"],
    },
)