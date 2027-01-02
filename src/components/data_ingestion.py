import os
import sys
from src.exeption import CustomExeption
from src.logger import logging
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from dataclasses import dataclass  #create class variable

from src.components.data_transformation import Datatransformation
from src.components.data_transformation import DataTransformationConfig

from src.components.model_trainer import ModelTrainerConfig
from src.components.model_trainer import ModelTraining


##Any required Input to perform data ingetion 
@dataclass  #help to define class variable which usually done with the help of __init__
class DataIngestionConfig:
    train_data_path : str = os.path.join('artifacts','train.csv') #all the trained data save at this path artifact is flder
    test_data_path : str = os.path.join('artifacts','test.csv')
    raw_data_path : str = os.path.join('artifacts','raw.csv')

class DataIngestion:
    def __init__(self):
        self.ingestion_config=DataIngestionConfig()

    #write code to retrive data from databases
    def initiate_data_ingestion(self):
        logging.info("Entered the data ingestion method or component")
        try:
            df = pd.read_csv("notebook/data/stud.csv")
            logging.info('Read the dataset as dataframe')

            os.makedirs(os.path.dirname(self.ingestion_config.train_data_path),exist_ok=True)
            df.to_csv(self.ingestion_config.raw_data_path,index=False,header=True)

            logging.info("train_test_split initiated")
            train_set,test_set = train_test_split(df,test_size=0.2,random_state=42)

            train_set.to_csv(self.ingestion_config.train_data_path,index=False,header=True)
            test_set.to_csv(self.ingestion_config.test_data_path,index=False,header=True)

            logging.info("Ingestion is completed")
            return(
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path
            )
            
        except Exception as e:
            raise CustomExeption(e,sys)

if __name__ == "__main__":

    obj = DataIngestion()
    train_data,test_data = obj.initiate_data_ingestion()

    data_transformation  = Datatransformation()
    train_arr,test_arr,_ = data_transformation.initiate_transformation(train_data,test_data)

    model_trainer = ModelTraining()
    print(model_trainer.training(train_arr,test_arr))