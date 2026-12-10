import sys,boto3
from botocore import UNSIGNED
from botocore.config import Config
s3=boto3.client('s3',config=Config(signature_version=UNSIGNED))
def ls(b,p,delim='/',maxn=300):
    print(f"== s3://{b}/{p}")
    try: r=s3.list_objects_v2(Bucket=b,Prefix=p,Delimiter=delim,MaxKeys=maxn)
    except Exception as e: print('ERR',e);return
    for c in r.get('CommonPrefixes',[]): print('  DIR',c['Prefix'])
    for o in r.get('Contents',[]): print('  ',o['Size'],o['Key'])
    if r.get('IsTruncated'): print('  ...truncated')
for a in sys.argv[1:]:
    b,_,p=a.partition('/'); ls(b,p)
