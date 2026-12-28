from setuptools import find_packages,setup
from typing import List

HYPHEN_E_DOT = '-e .'
def get_req(file_path:str)->List[str]:
    '''
    This function Return List of Req
    '''

    requirement =[]
    with open(file_path) as file_obj:
        requirement = file_obj.readlines()
        requirement = [req.replace("\n","") for req in requirement]

        if HYPHEN_E_DOT in requirement:
            requirement.remove(HYPHEN_E_DOT)

    return requirement

setup(
    name="ML_PROJECT",
    version="0.0.1",
    author ="Ashutosh",
    author_email="yadavashutosh09013@gmail.com",
    packages=find_packages(),
    install_requires=get_req('requirements.txt')
)