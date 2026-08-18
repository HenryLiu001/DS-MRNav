from setuptools import find_packages, setup

setup(name='ds-mrnav-env',
      version='1.0.0',
      packages=find_packages(),
      install_requires=['gym==0.20.0'],
      author='henryliu',
      author_email='henryliu@mail.nankai.edu.cn',
      license='MIT',
      description='Gym environment for DS-MRNav',
)
