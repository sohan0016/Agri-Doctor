"""Run this to find your correct watsonx.ai Project ID."""
from dotenv import load_dotenv
load_dotenv()
import os

from ibm_watsonx_ai import Credentials, APIClient

creds = Credentials(url=os.environ['WATSONX_URL'], api_key=os.environ['WATSONX_API_KEY'])
try:
    client = APIClient(creds)
    projects = client.projects.list()
    print("\nYour available watsonx.ai projects:")
    print("-" * 60)
    if hasattr(projects, 'resources'):
        for p in projects.resources:
            meta = p.get('metadata', {})
            ent  = p.get('entity', {})
            print(f"  Name : {ent.get('name', '?')}")
            print(f"  ID   : {meta.get('id', '?')}")
            print()
    else:
        print(projects)
    print("-" * 60)
    print("Copy the correct ID and paste it into your .env as WATSONX_PROJECT_ID=")
except Exception as e:
    print(f"Error: {type(e).__name__}: {str(e)[:400]}")
