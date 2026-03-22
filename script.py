
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,precision_score
import sklearn
import joblib
import boto3
import pathlib
from io import StringIO
import argparse
import os 
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error  

def model_fn(model_dir):
    model = joblib.load(os.path.join(model_dir, "model.joblib"))
    return model

def predict_fn(input_data, model):
    return model.predict(input_data)

if __name__ == '__main__':
    print('extracting the [INFO]')
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_estimators',type=int,default=100)
    parser.add_argument('--random_state',type=int,default=0)

    ##data,model and o/p dir
    parser.add_argument('--model_dir',type=str,default=os.getenv('SM_MODEL_DIR'))
    parser.add_argument('--train',type=str,default=os.getenv('SM_CHANNEL_TRAIN'))
    parser.add_argument('--test',type=str,default=os.getenv('SM_CHANNEL_TEST'))
    parser.add_argument('--train_file', type=str, default='train.csv')
    parser.add_argument('--test_file', type=str, default='test.csv')
    args,_ = parser.parse_known_args()
    print('SKlearn==',sklearn.__version__)
    print('joblib==',joblib.__version__)
    test_df = pd.read_csv(os.path.join(args.test,args.test_file))
    train_df = pd.read_csv(os.path.join(args.train,args.train_file))

    features = [col for col in train_df.columns if col!='Engagement_Rate_%']
    train_label = train_df['Engagement_Rate_%']
    test_label = test_df['Engagement_Rate_%']
    x_train = train_df[features]
    x_test = test_df[features]
    y_train = train_label
    y_test = test_label
    
    rf = RandomForestRegressor(n_estimators=args.n_estimators,random_state=args.random_state,verbose=2,n_jobs=1)
    rf.fit(x_train,y_train)
    print(f'the training is completed')
    model_path = os.path.join(args.model_dir,'model.joblib')
    joblib.dump(rf,model_path)
    print(f'saving the model on path {model_path}')
    y_pred = rf.predict(x_test)
    mse = mean_squared_error(y_test,y_pred)
    print(f'the mse is {mse}')    
