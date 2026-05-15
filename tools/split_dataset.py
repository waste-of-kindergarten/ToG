import json
import random

with open('graliqa.json', 'r', encoding='utf-8') as f:
    original_data = json.load(f)

random.shuffle(original_data)
new_data = original_data[:200]

with open('graliqa_200.json', 'w', encoding='utf-8') as f:
    json.dump(new_data, f)