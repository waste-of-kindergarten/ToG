import json
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--filename",type=str,default="", help="filename to process with only prefix")
args = parser.parse_args() 

def jsonl_to_json():
    with open(args.filename + ".jsonl", 'r') as infile:
        with open(args.filename + ".json", 'w') as outfile:
            json_lines = infile.readlines()
            json_list = [json.loads(line) for line in json_lines]
            json.dump(json_list, outfile, indent=4)

# 用法示例
jsonl_to_json()
