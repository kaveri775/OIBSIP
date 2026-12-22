import urllib.request
import zipfile
import os

url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"

print("Downloading dataset...")

urllib.request.urlretrieve(url, "dataset.zip")

print("Extracting dataset...")

with zipfile.ZipFile("dataset.zip", "r") as zip_ref:
    zip_ref.extractall(".")

os.remove("dataset.zip")

print("Dataset downloaded successfully!")