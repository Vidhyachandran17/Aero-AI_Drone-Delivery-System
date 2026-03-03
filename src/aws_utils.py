import boto3
import os
from botocore.exceptions import ClientError

s3 = boto3.client('s3')
ses = boto3.client('ses', region_name='us-east-1')  # choose correct region

def upload_file_to_s3(local_path, bucket, key):
    s3.upload_file(local_path, bucket, key)
    return f"s3://{bucket}/{key}"

def download_file_from_s3(bucket, key, local_path):
    s3.download_file(bucket, key, local_path)
    return local_path
