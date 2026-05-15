#! /bin/bash

PYTHON_ENV=$1
LLM_type=$2

source $PYTHON_ENV/bin/activate

DATASETS=("webqsp") # "grailqa" "webquestions")

for data in "${DATASETS[@]}"; do 
    cd ToG
    dataname=${data}_200
    echo "processing $dataname for ToG"

    filename=ToG_${dataname}_${LLM_type}
    python main_freebase.py --dataset $dataname --max_length 2048 --prune_tools llm --LLM_type $LLM_type --start 199

    cp ../output/${filename}.jsonl ../tools
    cd ../tools
    python jsonl2json.py --filename ${filename}
    python de_duplicate.py --filename ${filename}

    cp ${filename}_de.json ../eval
    rm *.json
    rm *.jsonl

    cd ../eval
    python eval.py --dataset $data --LLM_type $LLM_type --output_file ${filename}_de.json --constraints_refuse True
    rm *_de.json
    cd .. 
done 

for data in "${DATASETS[@]}"; do 
    cd ToG
    dataname=${data}_200
    echo "processing $dataname for RoCG"

    filename=RoCG_${dataname}_${LLM_type}
    python gf.py --dataset $dataname --LLM_type $LLM_type --start 199

    cp ../output/${filename}.jsonl ../tools
    cd ../tools
    python jsonl2json.py --filename ${filename}
    python de_duplicate.py --filename ${filename}

    cp ${filename}_de.json ../eval
    rm *.json
    rm *.jsonl

    cd ../eval
    python eval.py --dataset $data --LLM_type $LLM_type --output_file ${filename}_de.json --constraints_refuse True
    rm *_de.json
    cd .. 
done 

echo "all done"
