from pathlib import Path
from setuptools import find_namespace_packages, setup

setup(
    name="diffusion_policy",
    version="0.1.0",
    packages=find_namespace_packages(include=["diffusion_policy*"]),
    install_requires=[
        "diffusers",
        "tensorboard",
        "wandb",
        "mani_skill"
    ],
    description="A minimal setup for Diffusion Policy for ManiSkill",
    long_description=Path("README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
)
