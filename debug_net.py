from curl_cffi import requests as cffi_requests
import json

url = "https://push2his.eastmoney.com/api/qt/stock/kline/get?fields1=f1&fields2=f51&secid=0.000001&klt=101&fqt=1&beg=20240101&end=20260203"
headers = {'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'}

print("--- Test 10: curl_cffi ---")
try:
    # Impersonate Chrome to bypass TLS fingerprinting
    r = cffi_requests.get(url, headers=headers, impersonate="chrome110", timeout=10)
    print(f"Status: {r.status_code}")
    print(f"Content length: {len(r.content)}")
    if r.status_code == 200:
        data = r.json()
        print("JSON parse success")
        if data.get('data'):
             print(f"Data klines: {len(data['data'].get('klines', []))}")
except Exception as e:
    print(f"Error: {e}")
