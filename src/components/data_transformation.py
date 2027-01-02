import os
import sys 
import pandas as pd
import numpy as np
import pickle

from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from dataclasses import dataclass
from src.utils import save_obj
from src.logger import logging
from src.exeption import CustomExeption

@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path = os.path.join("artifacts","preprocessor.pkl")

class Datatransformation:
    def __init__(self):
        self.data_transformation=DataTransformationConfig()

    def get_data_transformer_obj(self):
        

        try:
            num_features = ['reading_score', 'writing_score']
            cat_features = ['gender', 'race_ethnicity', 'parental_level_of_education', 'lunch',
                   'test_preparation_course']
            
            num_pipeline = Pipeline(
                        steps=[
                            ('simple_imputer',SimpleImputer(strategy='median')),
                            ("standard_scaler",StandardScaler())
                        ]
                    )
            cat_pipeline=Pipeline(
                steps=[
                    ("simple_imputer",SimpleImputer(strategy='most_frequent')),
                    ("ohe",OneHotEncoder(drop='first')),
                    ('standard_scaler',StandardScaler(with_mean=False))
                ]
            )
            logging.info(f"Categorical columns: {cat_features}")
            logging.info(f"Numerical columns: {num_features}")
            preprocessor = ColumnTransformer([
                ("num_pipeline",num_pipeline,num_features),
                ("cat_pipeline",cat_pipeline,cat_features)
            ])

            logging.info("Transformation done")
            return preprocessor
        except Exception as e:
            CustomExeption(e,sys)

    def initiate_transformation(self,train_path,test_path):
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            logging.info("Reading train and test data")

            preprocessor_obj = self.get_data_transformer_obj()
            target_col = "math_score"

            input_feature_train_df = train_df.drop(columns=[target_col])
            target_feature_train_df = train_df[target_col]

            input_feature_test_df = test_df.drop(columns=[target_col])
            target_feature_test_df = test_df[target_col]

            input_feature_train_arr = preprocessor_obj.fit_transform(input_feature_train_df)
            input_feature_test_arr = preprocessor_obj.transform(input_feature_test_df)

            train_arr = np.c_[
                input_feature_train_arr,np.array(target_feature_train_df)
            ]

            test_arr = np.c_[
                input_feature_test_arr,np.array(target_feature_test_df)
            ]

            save_obj(

                file_path=self.data_transformation.preprocessor_obj_file_path,
                obj=preprocessor_obj

            )

            logging.info("Saving preproccessed object")

            return (
                train_arr,
                test_arr,
                self.data_transformation.preprocessor_obj_file_path
            )
        except Exception as e:
            raise CustomExeption(e,sys)
        