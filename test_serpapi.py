import os
import requests
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("SERPAPI_KEY")
print(f"API Key: {api_key}")

if api_key:
    url = "https://serpapi.com/search"
    params = {
        "q": "site:naukri.com data scientist jobs in pune 10 years experience",
        "api_key": api_key,
        "engine": "google",
        "num": 5
    }
    resp = requests.get(url, params=params)
    print(f"Status: {resp.status_code}")
    print(f"Response: {resp.text[:500]}")
else:
    print("No API key found")