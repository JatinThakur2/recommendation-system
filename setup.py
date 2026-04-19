"""
Setup script for Recommendation System project.
Install: pip install -e .
Author: Jatin Thakur | Roll No: 255030001
"""

from setuptools import setup, find_packages

setup(
    name="recsys_project",
    version="1.0.0",
    author="Jatin Thakur",
    description="Build a Recommendation System from Scratch — Complete Implementation",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "scikit-learn>=1.0.0",
        "torch>=1.9.0",
        "matplotlib>=3.4.0",
        "seaborn>=0.11.0",
        "flask>=2.0.0",
        "scipy>=1.7.0",
        "requests>=2.26.0",
        "joblib>=1.1.0",
    ],
    extras_require={
        "svd": ["scikit-surprise>=1.1.3"],
    },
)
