"""
IDS Project Setup
=================
Installation script for the IDS project.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="ids-project",
    version="1.0.0",
    author="IDS Project Team",
    description="Time Series Intrusion Detection System using Deep Learning",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-repo/ids-project",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Education",
        "Topic :: Security",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "plotly>=5.17.0",
        "scikit-learn>=1.3.0",
        "xgboost>=1.7.0",
        "torch>=2.0.0",
        "flask>=2.3.0",
        "dash>=2.14.0",
        "dash-bootstrap-components>=1.5.0",
        "statsmodels>=0.14.0",
        "joblib>=1.3.0",
        "pyarrow>=12.0.0",
        "tqdm>=4.66.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "ids=main:main",
        ],
    },
)
