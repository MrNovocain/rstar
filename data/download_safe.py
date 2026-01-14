import requests
import pathlib
import os

# Data Directory
RAW_DIR = pathlib.Path("data/raw/safe")
RAW_DIR.mkdir(parents=True, exist_ok=True)

# Direct URLs discovered by browser subagent
SAFE_URLS = {
    "2025": "https://www.safe.gov.cn/en/file/file/20251208/01092659465e4cfd9961862965854108.xlsx?n=xlsx",
    "2024": "https://www.safe.gov.cn/en/file/file/20250107/cccae56ba9204e43821b62c8441bbea8.xlsx?n=xlsx",
    "2023": "https://www.safe.gov.cn/en/file/file/20240124/612f20d0024b41ec9d8ece9250b922cf.xlsx?n=xlsx",
    "2022": "https://www.safe.gov.cn/en/file/file/20230131/99ae51feb9114aad94ef12715ab95cda.xlsx?n=xlsx",
    "2021": "https://www.safe.gov.cn/en/file/file/20220128/b62ccc0d28dc401ba16712f592ecd2a0.xlsx?n=xlsx",
    "2020": "https://www.safe.gov.cn/en/file/file/20210207/ee2bb9252b934a7bad758e79c52b5b5f.xls?n=xlsx",
    "2019": "https://www.safe.gov.cn/safe/file/file/20200109/ac7f28cce4e640d1a1689e998c2efc40.xls?n=xlsx",
    "2018": "https://www.safe.gov.cn/en/file/file/20190123/e2b1acc52c734c0da3d26c693d74c885.xls?n=xlsx",
    "2017": "https://www.safe.gov.cn/en/file/file/20180517/fb97784244b64558beb1b21b7a4def4b.xlsx?n=Official%20reserve%20assets%EF%BC%882017%EF%BC%89",
    "2016": "https://www.safe.gov.cn/en/file/file/20180517/54673fdd29784f43add070617ebe17ec.xlsx?n=Official%20reserve%20assets%EF%BC%882016%EF%BC%89",
    "2015": "https://www.safe.gov.cn/en/file/file/20180517/f6b4e78a7ce4478094aa1500049f60b7.xls?n=Official%20reserve%20assets%EF%BC%882015.06-2015.12%EF%BC%89"
}

def download_file(year, url):
    print(f"Downloading data for {year}...")
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
        response = requests.get(url, headers=headers, timeout=60)
        response.raise_for_status()
        
        # Determine extension
        ext = ".xlsx"
        if ".xls" in url.lower() and "xlsx" not in url.lower().split("?")[0]:
            ext = ".xls"
        
        filename = RAW_DIR / f"safe_ora_{year}{ext}"
        filename.write_bytes(response.content)
        print(f"  Success: {filename}")
    except Exception as e:
        print(f"  Failed: {e}")

def main():
    print("Starting manual download of SAFE ORA data...")
    for year, url in SAFE_URLS.items():
        download_file(year, url)
    print("Download complete.")

if __name__ == "__main__":
    main()
