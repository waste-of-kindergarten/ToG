from tqdm import tqdm
import argparse
from utils import *
from freebase_func import *
import random
from client import *

# =============================================================================
# [ToG + Freebase] 最终写入每条样本的 JSON/JSONL 字段说明
# -----------------------------------------------------------------------------
# 输出由 save_2_jsonl() 追加写入 ToG_{dataset}.jsonl，字典中含:
#   - "results": 模型生成的最终作答字符串（评估/后处理读此字段）
#   - "reasoning_chains": 图搜索得到的三元组链
# 得到 "results" 的路径共 4 类（下文用 [#results-path-*] 标出）:
#   path-1: 无 topic_entity -> generate_without_explored_paths()
#   path-2: reasoning() 判定可结束 -> 保存 reasoning 的完整 LLM 回复
#   path-3: half_stop() -> generate_answer() 基于已有 triplets 生成（多处调用）
#   path-4: 搜完 depth 仍未写入 -> generate_without_explored_paths()
# =============================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str,
                        default="webqsp", help="choose the dataset.")
    parser.add_argument("--max_length", type=int,
                        default=256, help="the max length of LLMs output.")
    parser.add_argument("--temperature_exploration", type=float,
                        default=0.4, help="the temperature in exploration stage.")
    parser.add_argument("--temperature_reasoning", type=float,
                        default=0, help="the temperature in reasoning stage.")
    parser.add_argument("--width", type=int,
                        default=3, help="choose the search width of ToG.")
    parser.add_argument("--depth", type=int,
                        default=3, help="choose the search depth of ToG.")
    parser.add_argument("--remove_unnecessary_rel", type=bool,
                        default=True, help="whether removing unnecessary relations.")
    parser.add_argument("--LLM_type", type=str,
                        default="gpt-3.5-turbo", help="base LLM model.")
    parser.add_argument("--opeani_api_keys", type=str,
                        default="", help="if the LLM_type is gpt-3.5-turbo or gpt-4, you need add your own openai api keys.")
    parser.add_argument("--num_retain_entity", type=int,
                        default=5, help="Number of entities retained during entities search.")
    parser.add_argument("--prune_tools", type=str,
                        default="llm", help="prune tools for ToG, can be llm (same as LLM_type), bm25 or sentencebert.")
    parser.add_argument("--start",type=int,default=0)
    
    args = parser.parse_args()

    datas, question_string = prepare_dataset(args.dataset)
    print("Start Running ToG on %s dataset." % args.dataset)
    for ind,data in enumerate(tqdm(datas)):
        if ind < args.start:
            continue 
        question = data[question_string]
        topic_entity = data['topic_entity']
        cluster_chain_of_entities = []
        if len(topic_entity) == 0:
            # [#results-path-1] 无主题实体：仅用 CoT 式 prompt 直接生成最终 results
            print("no topic entity, generate without explored paths")
            results = generate_without_explored_paths(question, args)
            save_2_jsonl(question, results, [], file_name=args.dataset,llm_name=args.LLM_type)
            continue
        pre_relations = []
        pre_heads= [-1] * len(topic_entity)
        flag_printed = False
        for depth in range(1, args.depth+1):
            current_entity_relations_list = []
            i=0
            for entity in topic_entity:
                if entity!="[FINISH_ID]":
                    head = pre_heads[i] if i < len(pre_heads) else -1
                    retrieve_relations_with_scores = relation_search_prune(entity, topic_entity[entity], pre_relations, head, question, args)  # best entity triplet, entitiy_id
                    current_entity_relations_list.extend(retrieve_relations_with_scores)
                i+=1
            total_candidates = []
            total_scores = []
            total_relations = []
            total_entities_id = []
            total_topic_entities = []
            total_head = []

            for entity in current_entity_relations_list:
                if entity['head']:
                    entity_candidates_id = entity_search(entity['entity'], entity['relation'], True)
                else:
                    entity_candidates_id = entity_search(entity['entity'], entity['relation'], False)
                
                if args.prune_tools == "llm":
                    if len(entity_candidates_id) >=20:
                        entity_candidates_id = random.sample(entity_candidates_id, args.num_retain_entity)

                if len(entity_candidates_id) ==0:
                    continue
                scores, entity_candidates, entity_candidates_id = entity_score(question, entity_candidates_id, entity['score'], entity['relation'], args)
                
                total_candidates, total_scores, total_relations, total_entities_id, total_topic_entities, total_head = update_history(entity_candidates, entity, scores, entity_candidates_id, total_candidates, total_scores, total_relations, total_entities_id, total_topic_entities, total_head)
            
            if len(total_candidates) ==0:
                # [#results-path-3a] 本层无候选实体 -> half_stop 内 generate_answer -> save_2_jsonl
                half_stop(question, cluster_chain_of_entities, depth, args)
                flag_printed = True
                break
                
            flag, chain_of_entities, entities_id, pre_relations, pre_heads = entity_prune(total_entities_id, total_relations, total_candidates, total_topic_entities, total_head, total_scores, args)
            cluster_chain_of_entities.append(chain_of_entities)
            if flag:
                stop, results = reasoning(question, cluster_chain_of_entities, args)
                if stop:
                    print("ToG stoped at depth %d." % depth)
                    # [#results-path-2] LLM 判定信息足够：results = reasoning 的完整回复（含 {Yes} 等）
                    save_2_jsonl(question, results, cluster_chain_of_entities, file_name=args.dataset,llm_name=args.LLM_type)
                    flag_printed = True
                    break
                else:
                    print("depth %d still not find the answer." % depth)
                    flag_finish, entities_id = if_finish_list(entities_id)
                    if flag_finish:
                        # [#results-path-3b] 推理未收敛但实体列表已结束 -> half_stop
                        half_stop(question, cluster_chain_of_entities, depth, args)
                        flag_printed = True
                    else:
                        topic_entity = {entity: id2entity_name_or_type(entity) for entity in entities_id}
                        continue
            else:
                # [#results-path-3c] entity_prune 失败（如分数全为 0）-> half_stop
                half_stop(question, cluster_chain_of_entities, depth, args)
                flag_printed = True
        
        if not flag_printed:
            # [#results-path-4] 完整 depth 循环结束仍未写入：无探索链，仅用 CoT 生成 results
            print("flag not printed, generate without explored paths")
            print("question: ", question)
            print("args: ", args)
            results = generate_without_explored_paths(question, args)
            print("results: ", results)
            save_2_jsonl(question, results, [], file_name=args.dataset,llm_name=args.LLM_type)



