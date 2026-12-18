"""Run the public offline cognitive examples."""
import json
from .demo import all_demos

if __name__ == "__main__":
    print(json.dumps(all_demos(),ensure_ascii=False,allow_nan=False,indent=2))
