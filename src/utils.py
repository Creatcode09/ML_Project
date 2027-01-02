import numpy as np
import pandas as pd
import os
import sys
import dill
from src.exeption import CustomExeption
from sklearn.metrics import r2_score

def save_obj(file_path,obj):

    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path,exist_ok=True)
        
        with open(file_path,"wb") as file_obj:
            dill.dump(obj,file_obj)

    except Exception as e:
        CustomExeption(e,sys)

def evaluate_model(X_train,X_test,y_train,y_test,models):
    score={}
    try:
        for i in range(0,len(list(models))):
            model = list(models.values())[i]

            model.fit(X_train,y_train)
            #y_train_predict= model.predict(X_train)
            y_test_predict = model.predict(X_test)

            model_r2 = r2_score(y_test,y_test_predict)

            model_list = list(models.keys())
            score = {model_list[i]:model_r2}

        return score

    except Exception as e:
        raise CustomExeption(e,sys)