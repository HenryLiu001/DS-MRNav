from setuptools import find_packages, setup

setup(
    name='ds-mrnav',
    packages=find_packages(include=('ds_mrnav', 'ds_mrnav.*')),
    version='1.0.0',
    include_package_data=True,
    package_data={
        'ds_mrnav.policy_test': ['*.yaml', '*.pt', 'maps/*.png'],
        'ds_mrnav.policy_train': ['*.yaml', '*.pth', 'maps/*.png', 'maps/*.yaml'],
    },
    install_requires=[
        'matplotlib',
        'numpy',
        'Pillow',
        'PyYAML',
        'scipy',
        'torch',
        'transforms3d',
        'gym==0.20.0',
        'mpi4py',
    ],
    description='Official implementation of DS-MRNav',
    author='henryliu',
    author_email='henryliu@mail.nankai.edu.cn',
    license='MIT',
    python_requires='>=3.8',
)
