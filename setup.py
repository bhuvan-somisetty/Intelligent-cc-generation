from setuptools import find_packages, setup

setup(
    name="intelligent-cc",
    version="0.1.0",
    packages=find_packages(exclude=["tests*"]),
    python_requires=">=3.10",
    install_requires=[
        "tensorflow>=2.13.0",
        "tensorflow-hub>=0.14.0",
        "librosa>=0.10.0",
        "soundfile>=0.12.0",
        "opencv-python>=4.8.0",
        "mediapipe>=0.10.0",
        "numpy>=1.24.0",
    ],
    entry_points={
        "console_scripts": [
            "intelligent-cc=main:main",
        ],
    },
)
