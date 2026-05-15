import json
from collections import OrderedDict
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--filename",type=str,default="", help="filename to process with only prefix")
args = parser.parse_args()

with open(args.filename + ".json", "r", encoding="utf-8") as file:
    data = json.load(file)

result = list(OrderedDict((item['question'], item) for item in data).values())

with open(args.filename + "_de.json", "w", encoding="utf-8") as file:
    json.dump(result, file, ensure_ascii=False)
