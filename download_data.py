import urllib.request
import zipfile
import os

URL      = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
ZIP_PATH = "data/smsspamcollection.zip"
OUT_DIR  = "data/"

os.makedirs(OUT_DIR, exist_ok=True)

urllib.request.urlretrieve(URL, ZIP_PATH)

with zipfile.ZipFile(ZIP_PATH, "r") as z:
    z.extractall(OUT_DIR)


os.remove(ZIP_PATH)
print(" Tout est ok, save dans : data/SMSSpamCollection")
