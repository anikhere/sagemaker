import boto3
import os 

class S3:
    def __init__(self,bucket_name,region_name):
        self.bucket_name = bucket_name
        self.connector = boto3.client('s3',region_name = region_name)
        self.region_name = region_name
        print(f'successfully connected s3')
    
    def upload_to_csv(self,local_path,s3_key):
        self.connector.upload_file(local_path,self.bucket_name,s3_key)
        print(f'uploaded{local_path} to {s3_key} in the {self.bucket_name}')
    
    def download_from_csv(self,s3_key,local_path):
        self.connector.download_file(self.bucket_name,s3_key,local_path)
        print(f'uploaded {s3_key} to local_path')

