# ToG

-------------------------
自动化测试脚本autorun.sh

1. 
  a. 在执行前请修改好 utils.py 中的llm的访问方法（传统ToG）；
  b. 和 gf.py 中的run_llm函数中llm的访问方法（新ToG）;
  c. 在 gf.py 中有一个全局变量CHUNK, 请根据模型大小自行更改CHUNK的大小，例如我的测试中：
  
  \# deepseek-reasoner 100
  \# 14b 12
  \# 32b 40
  \# 70b 60

2. 执行脚本一次会使用特定的LLM， 对ToG和新方法（暂且叫RoCG）运行所有测试集一次, 只要使用的LLM不同，结果不会被覆盖（accuracy在eval中,jsonl在output中）

3. 该脚本已经被测试过一次， 如果有疑问或者bug可以向我反馈

示例: 

```bash
./autorun.sh /cephyr/users/shihaox/Alvis/naiss/togenv Qwen3-14B
```

其中第一个参数是python环境路径，第二个参数是LLM_type.

-------------------------

The code for paper: ["Think-on-Graph: Deep and Responsible Reasoning of Large Language Model on Knowledge Graph"](https://arxiv.org/pdf/2307.07697.pdf).

The original repo for ToG is [Here](https://github.com/GasolSun36/ToG).

## News!
Our paper is accepted by ICLR 2024 🥳🥳🥳.


## Here is the illustration of ToG:

![image](https://github.com/GasolSun36/ToG/blob/main/assets/demo.png)

## The pipeline of ToG:

![image](https://github.com/GasolSun36/ToG/blob/main/assets/methods.png)

## Project Structure
- `requirements.txt`: Pip environment file.
- `data/`: Evaluation datasets. See `data/README.md` for details.
- `CoT/`: CoT methods. See `CoT/README.md` for details.
- `eval/`: Evaluation script. See `eval/README.md` for details.
- `Freebase/`: Freebase environment setting. See `Freebase/README.md` for details.
- `Wikidata/`: Wikidata environment setting. See `Wikidata/README.md` for details.
- `tools/`: Common tools used in ToG. See `tools/README.md` for details.
- `ToG/`: Source codes.
  - `client.py`: Pre-defined Wikidata APIs, copy from `Wikidata/`.
  - `server_urls.txt`: Wikidata server urls, copy from `Wikidata/`.
  - `main_freebase.py`: The main file of ToG where Freebase as KG source. See `README.md` for details.
  - `main_wiki.py`: Same as above but using Wikidata as KG source. See `README.md` for details.
  - `prompt_list.py`: The prompts for the ToG to pruning, reasoning and generating.
  - `freebase_func.py`: All the functions used in `main_freebase.py`.
  - `wiki_func.py`: All the functions used in `main_wiki.py`.
  - `utils.py`: All the functions used in ToG.

## Get started
Before running ToG, please ensure that you have successfully installed either **Freebase** or **Wikidata** on your local machine. The comprehensive installation instructions and necessary configuration details can be found in the `README.md` file located within the respective folder.

The required libraries for running ToG can be found in `requirements.txt`.

When using the Wikidata service, copy the `client.py` and `server_urls.txt` files from the `Wikidata` directory into the `ToG` folder.


# How to run
See `ToG/` README.md

# How to eval
Upon obtaining the result file, such as `ToG_cwq.jsonl`, you should using the `jsonl2json.py` script from the `tools` directory to convert the `ToG_cwq.jsonl` to `ToG_cwq.json`. Then, evaluate using the script in the `eval` folder (see `README.md` in `eval` folder).


# How to cite
If you interested or inspired by this work, you can cite us by:
```sh
@misc{sun2023thinkongraph,
      title={Think-on-Graph: Deep and Responsible Reasoning of Large Language Model with Knowledge Graph}, 
      author={Jiashuo Sun and Chengjin Xu and Lumingyuan Tang and Saizhuo Wang and Chen Lin and Yeyun Gong and Heung-Yeung Shum and Jian Guo},
      year={2023},
      eprint={2307.07697},
      archivePrefix={arXiv},
      primaryClass={cs.CL}
}
```

# Experiment:

![image](https://github.com/GasolSun36/ToG/blob/main/assets/experiments.png)


# Application:

![image](https://github.com/GasolSun36/ToG/blob/main/assets/application.png)



# Claims
This project uses the Apache 2.0 protocol. The project assumes no legal responsibility for any of the model's output and will not be held liable for any damages that may result from the use of the resources and output.

# FYI
We are looking for self-motivated interns at IDEA (Shenzhen). If you are interested in the topics of LLMs and KGs, please send us your resume by email. Our email address is xuchengjin@idea.edu.cn
