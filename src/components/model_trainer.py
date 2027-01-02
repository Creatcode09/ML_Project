import sys 
import pandas as pd
import numpy as np
import pickle
import os

from sklearn.metrics import mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor,AdaBoostRegressor
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression, Ridge,Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import RandomizedSearchCV
from catboost import CatBoostRegressor
from xgboost import XGBRegressor

from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from dataclasses import dataclass
from src.utils import save_obj,evaluate_model
from src.logger import logging
from src.exeption import CustomExeption

@dataclass
class ModelTrainerConfig():
    trainer_obj_file_path = os.path.join('artifacts','model.pkl')

class ModelTraining():
    def __init__(self):
        self.model_trainer = ModelTrainerConfig()

    def training(self,train_arr,test_arr):
        try:
            logging.info("Spliting train and test data")

            X_train,X_test,y_train,y_test = (
                train_arr[:,:-1],
                test_arr[:,:-1],
                train_arr[:,-1],
                test_arr[:,-1]
            )

            models = {
                "Linear Regression": LinearRegression(),
                "Lasso": Lasso(),
                "Ridge": Ridge(),
                "K-Neighbors Regressor": KNeighborsRegressor(),
                "Decision Tree": DecisionTreeRegressor(),
                "Random Forest Regressor": RandomForestRegressor(),
                "XGBRegressor": XGBRegressor(), 
                "CatBoosting Regressor": CatBoostRegressor(verbose=False),
                "AdaBoost Regressor": AdaBoostRegressor()
                }

            model_score :dict = evaluate_model(X_train=X_train,X_test=X_test,y_train=y_train,y_test=y_test,models=models)

            max_score = max(list(model_score.values()))

            if max_score<0.6:
                raise CustomExeption("No Best  Model Found",sys)

            max_score_model = list(models.keys())[list(model_score.values()).index(max_score)]
            best_model = models[max_score_model]

            logging.info("Saving model obj")
            save_obj(
                file_path=self.model_trainer.trainer_obj_file_path,
                obj = best_model
            )

            predicted = best_model.predict(X_test)
            score = r2_score(y_test,predicted)

            return score

        except Exception as e:
            raise CustomExeption(e,sys)


