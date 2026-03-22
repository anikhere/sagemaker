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


def load_model(model_dir):
    model = joblib.load(os.path.join(model_dir,"model.joblib"))
    return model

if __name__=='__main__':
    print('[Info] Extracting arguments')
    parser= argparse.ArgumentParser()
    
    #hyperparameter tuning
    parser.add_argument('--n_estimators',type=int,default=100)
    parser.add_argument('--random_state',type=int,default=0)

    ##data,model and o/p dir
    parser.add_argument('--model_dir',type=str,default=os.getenv('SM_MODEL_DIR'))
    parser.add_argument('--train',type=str,default=os.getenv('SM_CHANNEL_TRAIN'))
    parser.add_argument('--test',type=str,default=os.getenv('SM_CHANNEL_TEST'))
    parser.add_argument('--train_file', type=str, default='x_train_csv.csv')
    parser.add_argument('--test_file', type=str, default='x_test_csv.csv')

    args,_ = parser.parse_known_args()
    print('SKlearn==',sklearn.__version__)
    print('joblib==',joblib.__version__)

    test_df = pd.read_csv(os.path.join(args.test,args.test_file))
    train_df = pd.read_csv(os.path.join(args.train,args.train_file))

    features = [col for col in train_df.columns if col != 'Engagement_Rate_%']
    x_train = train_df[features].select_dtypes(include=['number'])
    x_test = test_df[features].select_dtypes(include=['number'])
    train_labels = train_df['Engagement_Rate_%']
    test_labels = test_df['Engagement_Rate_%']
    y_train = train_labels
    y_test = test_labels

    print()
    print(f'the shape are x_train {x_train.shape} x_test {x_test.shape}')
    print(f'now training the model rf')
    model = RandomForestRegressor(n_estimators=args.n_estimators,random_state=args.random_state,verbose=2,n_jobs=1)
    model.fit(x_train,y_train)

    print()

    model_path = os.path.join(args.model_dir,'model.joblib')
    joblib.dump(model,model_path)
    print(f'the model is saved at {model_path}')
    y_pred= model.predict(x_test)
    mse = mean_squared_error(y_test,y_pred)
    print(f'the mse is {mse}')
