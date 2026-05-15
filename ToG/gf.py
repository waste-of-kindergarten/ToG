import json
import re
import time
from SPARQLWrapper import SPARQLWrapper, JSON
from prompt_list import cot_prompt
from utils import prepare_dataset, save_2_jsonl
import openai
import argparse
from tqdm import tqdm
from rank_bm25 import BM25Okapi
from sentence_transformers import util
from sentence_transformers import SentenceTransformer
import torch

URL = 'http://[2a02:9a0:102:1701::11]:8891/sparql'
IRI = 'http://freebase.com'
RDF_NS = 'http://rdf.freebase.com/ns/'
CHUNK = 12 #100

# deepseek-reasoner 100
# 14b 12
# 32b 40
# 70b 60

QUERY_TEMPLATE_NEIGHBORS = f"PREFIX ns: <{RDF_NS}>" + """
SELECT ?rel ?obj ?name
WHERE {{
    ns:{0} ?rel ?obj .
    FILTER(isIRI(?obj))
    OPTIONAL {{
        ?obj ns:type.object.name ?name .
    }}
}}
"""

QUERY_TEMPLATE_ENTITY = f"PREFIX ns: <{RDF_NS}>" + """
SELECT ?name
WHERE {{
    ns:{0} ns:type.object.name ?name .
}}
"""

def abandon_rels(relation: str) -> bool:
    """
    确定性系统元数据免疫函数（沿用原版 ToG 规则）。
    这些关系属于 Freebase 底层框架属性，绝对不包含具体的事实推理路径。
    """
    rel = relation.removeprefix(RDF_NS)
    if (rel == "type.object.type" or 
        rel == "type.object.name" or 
        rel.startswith("common.") or 
        rel.startswith("freebase.") or 
        "sameAs" in rel):
        return True
    return False

class Prompt:
  @staticmethod
  def pruneRelation(question: str,num:int, relation_chains):
    chains_1 = []
    for chain in relation_chains:
      chain_1 = [rel.id for rel in chain]
      chain_str = " -> ".join(chain_1)
      chains_1.append(chain_str)
    chains_str = "\n".join(["["+ str(i) + "] " + chain for i,chain in enumerate(chains_1)])
    return \
f"""Given the question, here are several candidate relation chains explored from a knowledge graph. 
Your task is to carefully evaluate them and select UP TO {num} relation chains that are the MOST helpful for answering the question.

# Example
Q: The movie featured Miley Cyrus and was produced by Tobin Armbrust? 
Candidate-Relations:
[0] film.actor.film -> film.film.genre
[1] film.film.production_companies -> organization.organization.founders
[2] film.actor.film -> film.film.produced_by
[3] film.film.music -> music.artist.track
[4] film.film.starring -> film.performance.actor
A: [1, 2]

# Task
Q: {question}
Candidate-Relations: 
{chains_str}
A:"""

  

  @staticmethod
  def pruneEntities(question,num,chain_entities_dict: dict):
    lines = []
    global_idx = 0

    for chain, entities in chain_entities_dict.items():
      if not entities:
        continue 

      chain_parts = [ "[Entity] " + chain[i].name 
      if i % 2 == 0 else "[Relation] " + chain[i].id for i in range(len(chain))]
      chain_str = " -> ".join(chain_parts)
      lines.append(f"---\nExplored Path:\n{chain_str}\nCandidate-Entities:")
            
            # 3. 挂载底下的候选节点，使用全局连续编号
      for entity in entities:
          lines.append(f"[{global_idx}] {entity.name}")
          global_idx += 1

    if len(lines) != 0:
      packed_context_str = "\n".join(lines)
    else:
      return None
    prompt_str = f"""Given the question, here are several explored paths from a knowledge graph and their corresponding retrieved candidate entities.
Please evaluate ALL candidate entities across these different paths, and select UP TO {num} entities IN TOTAL that are the MOST helpful for answering the question.

# Example
Q: The movie featured Miley Cyrus and was produced by Tobin Armbrust?
---
Explored Path:
[Entity] Miley Cyrus -> [Relation] film.actor.film
Candidate-Entities:
[0] So Undercover
[1] The Last Song
---
Explored Path:
[Entity] Tobin Armbrust -> [Relation] film.film.produced_by
Candidate-Entities:
[2] Let Me In
[3] So Undercover
---
A: [0, 3]

# Task 
Q: {question}
{packed_context_str}
---
A:"""
    return prompt_str

  @staticmethod 
  def all_chain_reasoning(question,chains):
    chains_1 = []
    for chain in chains:
      chain_1 = [ "[Entity] " + chain[i].name 
      if i % 2 == 0 else "[Relation] " + chain[i].id for i in range(len(chain))]
      chain_str = " -> ".join(chain_1)
      chains_1.append(chain_str)
    chains_str = "\n".join(chains_1)
    return \
f"""Given the question and all associated retrieved knowledge graph chains, you are asked to answer whether it's sufficient for you to answer the question with ONLY these chains WITHOUT using your internal knowledge. You need to answer Yes or No. Then you need to answer the question in detail: if Yes, answer strictly based on the provided chains; if No, answer based on your internal knowledge. The Answer (i.e. "A:") should be followed by a concise noun phrase answer.

# Example 1
Q: The movie featured Miley Cyrus and was produced by Tobin Armbrust?
Chain-Explored:
[1] [Entity] Miley Cyrus -> [Relation] film.actor.film -> [Entity] The Last Song -> [Relation] film.film.produced_by -> [Entity] Adam Shankman
[2] [Entity] Miley Cyrus -> [Relation] film.actor.film -> [Entity] So Undercover -> [Relation] film.film.produced_by -> [Entity] Tobin Armbrust
Judgement: Yes 
Explanation: Based on Chain [2], we can see that Miley Cyrus acted in "So Undercover", and the produced_by relation points to Tobin Armbrust.
A: So Undercover

# Example 2
Q: Who is the director of the movie Inception?
Chain-Explored:
[1] [Entity] Inception -> [Relation] film.film.starring -> [Entity] Leonardo DiCaprio
[2] [Entity] Inception -> [Relation] film.film.genre -> [Entity] Science Fiction
Judgement: No
Explanation: The provided chains only give information about the starring actor and the genre. They do not mention the director. Based on my internal knowledge, Christopher Nolan directed Inception.
A: Christopher Nolan

# Task
Q: {question}
Chain-Explored: 
{chains_str}
Judgement:
Explanation:
A:"""


ENDPOINT = SPARQLWrapper(URL, IRI)
ENDPOINT.setReturnFormat(JSON)

def query_neighbors(entity: str):
  """
  returns list of triples where object can be entity or value
  """
  entity = entity.removeprefix(RDF_NS)
  query_neighbors = QUERY_TEMPLATE_NEIGHBORS.format(entity)
  ENDPOINT.setQuery(query_neighbors)
  dict_binding = ENDPOINT.queryAndConvert()['results']['bindings']
  list_neighbors = []
  for item in dict_binding:
    rel_uri = item['rel']['value']
    if abandon_rels(rel_uri):
      continue
    obj_uri = item['obj']['value']
    name = item['name']['value'] if 'name' in item else None 
    list_neighbors.append((rel_uri,obj_uri,name))
  return list_neighbors

def query_entity_name(entity: str):
  """
  returns the name of the entity as a string, or None if the name does not exist.
  """
  entity = entity.removeprefix(RDF_NS)
  query_name = QUERY_TEMPLATE_ENTITY.format(entity)
  ENDPOINT.setQuery(query_name)
  dict_binding = ENDPOINT.queryAndConvert()['results']['bindings']
  
  # 如果查到了结果，返回第一条数据的 value；如果列表为空，直接返回 None
  if dict_binding:
      return dict_binding[0]['name']['value']
  
  return None



def prune_pool_bm25(query, pr_pool, top_k=300):
    if len(pr_pool) <= top_k:
        return pr_pool

    # 1. 提取全英文实体名称作为 corpus，转小写匹配原版逻辑
    corpus = [str(ent.name).lower() for _, ent in pr_pool]
    tokenized_corpus = [doc.split(" ") for doc in corpus]
    
    bm25 = BM25Okapi(tokenized_corpus)
    tokenized_query = query.lower().split(" ")

    # 2. 获取全量打分
    doc_scores = bm25.get_scores(tokenized_query)

    # 3. 将分数与原始对象池打包排序，精准截断
    scored_pool = list(zip(doc_scores, pr_pool))
    scored_pool.sort(key=lambda x: x[0], reverse=True)

    # 只返回排在前面的 top_k 个 (chain, entity) 对象
    return [item[1] for item in scored_pool[:top_k]] 

sbert_model = SentenceTransformer('sentence-transformers/msmarco-distilbert-base-tas-b')

def prune_pool_sbert(query, pr_pool, top_k=150):
    if len(pr_pool) <= top_k:
        return pr_pool

    # 提取纯英文名称
    corpus = [str(ent.name) for _, ent in pr_pool]

    # 转换为张量向量
    query_embedding = sbert_model.encode(query, convert_to_tensor=True)
    corpus_embeddings = sbert_model.encode(corpus, convert_to_tensor=True)

    # 计算余弦相似度
    scores = util.cos_sim(query_embedding, corpus_embeddings)[0]

    # 利用 GPU/CPU 快速取出 Top-K 的索引
    top_results = torch.topk(scores, k=top_k)
    
    # 映射回原始的元组对象
    return [pr_pool[idx] for idx in top_results.indices.tolist()]

def prune_pool_hybrid_rrf(query, pr_pool, top_k=150, rrf_k=60):
    """
    使用 BM25 和 Sentence-BERT 双引擎同时打分，
    通过 RRF (倒数排序融合) 算法合并排名，返回最强 Top-K 对象。
    """
    if len(pr_pool) <= top_k:
        return pr_pool

    # 1. 提取统一的纯英文语料库
    corpus = [str(ent.name) for _, ent in pr_pool]
    
    # =================================================================
    # 引擎 A：BM25 (负责精准字面匹配)
    # =================================================================
    corpus_lower = [doc.lower() for doc in corpus]
    tokenized_corpus = [doc.split(" ") for doc in corpus_lower]
    bm25 = BM25Okapi(tokenized_corpus)
    
    tokenized_query = query.lower().split(" ")
    bm25_scores = bm25.get_scores(tokenized_query)
    
    # 获取 BM25 排名映射 (利用下标：按得分从大到小排序原始索引)
    bm25_ranked_idx = sorted(range(len(pr_pool)), key=lambda i: bm25_scores[i], reverse=True)
    # 构建映射字典：原索引 -> 名次 (0 是第一名)
    bm25_ranks = {original_idx: rank for rank, original_idx in enumerate(bm25_ranked_idx)}

    # =================================================================
    # 引擎 B：Sentence-BERT (负责深层语义匹配)
    # =================================================================
    query_embedding = sbert_model.encode(query, convert_to_tensor=True)
    corpus_embeddings = sbert_model.encode(corpus, convert_to_tensor=True)
    
    sbert_scores = util.cos_sim(query_embedding, corpus_embeddings)[0].tolist()
    
    # 获取 SBERT 排名映射
    sbert_ranked_idx = sorted(range(len(pr_pool)), key=lambda i: sbert_scores[i], reverse=True)
    sbert_ranks = {original_idx: rank for rank, original_idx in enumerate(sbert_ranked_idx)}

    # =================================================================
    # 终极融合：RRF 倒数排序计算
    # 公式: Score = 1 / (k + rank_A) + 1 / (k + rank_B)
    # =================================================================
    rrf_scored_pool = []
    for i in range(len(pr_pool)):
        # 计算综合融合得分 (排名越靠前，rank 值越小，得分越高)
        rrf_score = (1.0 / (rrf_k + bm25_ranks[i])) + (1.0 / (rrf_k + sbert_ranks[i]))
        rrf_scored_pool.append((rrf_score, pr_pool[i]))

    # 按融合总分从大到小绝对排序
    rrf_scored_pool.sort(key=lambda x: x[0], reverse=True)

    # 剥离出排在最前面的 top_k 个原始 (chain, entity) 对象
    return [item[1] for item in rrf_scored_pool[:top_k]]


class Entity:
  def __init__(self,id: str,name="Unnamed_Entity"):
    self.id = id
    self.name = name
  def __eq__(self, other):
    if isinstance(other, Entity):
      return self.id == other.id
    return False
  def __hash__(self):
    return hash(self.id)
  def __str__(self):
    return self.name

class Relation:
  def __init__(self,id: str):
    self.id = id.removeprefix(RDF_NS) 
  def __eq__(self, other):
    if isinstance(other, Relation):
      return self.id == other.id
    return False
  def __hash__(self):
    return hash(self.id)
  def __str__(self):
    return self.id

class Tree:
  def __init__(self,te: Entity,pre_head=None):
    self.root = te 
    self.flag = True 
    
    self.pre_head = pre_head
    self.children  = []
    self.isExpanded = False


  def isEmpty(self):
    return self.children == []

  def construct_children(self):
    # print("constructing children with depth", self.depth)
    if self.isExpanded:
      return
    for r,n in self.query_neighbors():
      # pre_head not none and the neighbor is pre_head, ignore 
      if self.pre_head is not None and n.id == self.pre_head.id:
        continue
      tr = Tree(n,pre_head=self.root)
      self.children.append([True,Relation(r),tr])
    
    self.isExpanded = True

  def expand_next_layer(self):
    if not self.flag:
      return 

    if not self.isExpanded:
      self.construct_children()
    else:
      for child in self.children:
        if child[0] and child[2].flag:
          child[2].expand_next_layer()



  def query_neighbors(self):
    tps = []
    for r,n,nm in query_neighbors(self.root.id):
      if nm is not None:
        e = Entity(n,nm)
      else:
        e = Entity(n)
      tps.append((r,e))
    return tps

  @staticmethod
  def get_rel_chains(rt: "Tree",depth=0,checkflag=True)  :
    if depth == 0 or (checkflag and not rt.flag):
      return []
    chains = []
    # print(len(rt.children),depth)
    for child in rt.children:
      # if flag checking is needed and flag is false
      if checkflag and not (child[0] and child[2].flag):
        # print("continue")
        continue
      rel = child[1]
      if depth == 1:
        chains.append((rel,))
      else:
        if not child[2].isEmpty():
          rest = Tree.get_rel_chains(child[2],depth - 1)
          # print("rest has length: ", len(rest))
          for c in rest: 
            temp_chain = (rel,) + c 
            chains.append(temp_chain)
        
    return list(set(chains))

  @staticmethod
  def get_entity_by_chain(rt: "Tree",depth=0,checkflag=True):
    if depth == 0 or not rt.flag:
      return dict() 
    if depth == 1:
      groups = dict()
      if not rt.isEmpty():
        # print("child number:", len(rt.children))
        for child in rt.children:
          if child[0]:
            if (rt.root,child[1]) in groups:
              groups[(rt.root,child[1])].append(child[2].root)
            else:
              groups[(rt.root,child[1])] = [child[2].root]
        return groups
      else:
        return dict()

    # depth > 1  
    groups = dict()
    if not rt.isEmpty():
      for child in rt.children:
        if child[0]:
          rest = Tree.get_entity_by_chain(child[2],depth - 1,checkflag)
          for k,v in rest.items():
            new_key = (rt.root,child[1]) + k
            if new_key in groups:
              groups[new_key].extend(v)
            else:
              groups[new_key] = list(v)
      return groups
    else:
      return dict()


  def mask_rel(self,chain: tuple[Relation]):
    # this function ignore the flag in entities, usually we use mask_rel before mask_ent, so all entities' flag should be True
    if len(chain) == 1:  
      for child in self.children:
        if child[0] and child[1].id == chain[0].id:
          child[0] = False
    else:
      for child in self.children:
        if child[0] and child[1].id == chain[0].id:
          child[2].mask_rel(tuple(list(chain)[1:]))
  
  def mask_ent(self,chain,entity: Entity):
    if self.flag:
      if len(chain) == 0 :
        if entity.id == self.root.id :
          self.flag = False 
      else:
        if self.root.id == chain[0].id:
          for child in self.children:
            if child[0] and child[1].id == chain[1].id:
              child[2].mask_ent(tuple(list(chain)[2:]), entity)
  
  def mask_ents(self, chain, entities):
    # 顶层防御：如果当前子树已被屏蔽，或传入的待屏蔽列表为空，直接退出
    if not self.flag or not entities:
      return

    if len(chain) == 0:
      # 极速查表：为了支持 O(1) 匹配，提取目标 ID 集合
      # 如果调用方直接传了 set 类型的 ID 集合，开销直接降为 0
      target_ids = {e.id for e in entities} if isinstance(entities, list) else entities
      
      if self.root.id in target_ids:
        self.flag = False 
    else:
      if self.root.id == chain[0].id:
        # 提前完成切片，避免在 for 循环内部反复切片制造内存垃圾
        next_chain = chain[2:]
        for child in self.children:
          # 仅当边有效，且关系 ID 完美吻合时，携带批量实体向下深入
          if child[0] and child[1].id == chain[1].id:
            child[2].mask_ents(next_chain, entities)
  # @staticmethod
  # def generate_all_chains(tr : "Tree"):
  #   res = []
  #   te = tr.root
  #   if not tr.isEmpty():
  #     for child in tr.children:
  #       if child[0]:
  #         rel = child[1]
  #         rest = Tree.generate_all_chains(child[2])
  #         for sub_chain in rest:
  #           res.append((te, rel) + sub_chain)
  #     return res
  #   else:
  #     return [(te,)] 

  @staticmethod
  def generate_all_chains(tr : "Tree"):
    res = []
    te = tr.root
    has_valid_child_chain = False  # 核心标记：用来判断是否有合法的子链
    
    if not tr.isEmpty():
      for child in tr.children:
        if child[0] and child[2].flag:  # 关系没有被掩盖
          rel = child[1]
          rest = Tree.generate_all_chains(child[2])
          
          # 只有当子节点确实返回了有效的链时，才把当前节点拼上去
          if rest: 
            has_valid_child_chain = True
            for sub_chain in rest:
              res.append((te, rel) + sub_chain)
              
    # 如果：
    # 1. 它原本就是叶子节点 (tr.isEmpty() == True)
    # 2. 它的所有边都在当前层被剪枝了 (child[0] 全为 False)
    # 3. 它的子节点在更深层全军覆没了 (rest 返回为空)
    # 那么，它自己就是这条链的合法终点！必须保留前面的路径。
    if not has_valid_child_chain:
      return [(te,)] 
      
    return res

def run_llm(prompt,temperature,engine,max_tokens=2048): # 2048
  openai.api_key = "EMPTY"
  openai.api_base = "http://10.21.30.54:5050/v1"
  engine = openai.Model.list()["data"][0]["id"]
  messages = [{"role":"system","content":"You are an AI assistant that helps people find information."}]
  message_prompt = {"role":"user","content":prompt}
  messages.append(message_prompt)
  f = 0
  while(f == 0):
    try:
      print("try running llm")
      response = openai.ChatCompletion.create(
        model=engine,#"deepseek-reasoner",
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens
      )
      result = response["choices"][0]['message']['content']
      f = 1
    except:
      print("openai error, retry")
      time.sleep(2)
  return result

def generate_without_explored_paths(question, args):
    prompt = cot_prompt + "\n\nQ: " + question + "\nA:"
    response = run_llm(prompt, args.temperature_reasoning, args.max_length)
    return response



def parse0(text):
  # 1. 预处理：彻底清除 deepseek 的 <think> 标签块
  clean_text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()

  # 2. 找到干净文本中所有的方括号内容
  matches = re.findall(r'\[(.*?)\]', clean_text, re.DOTALL)

  if matches:
      # 取最后一个方括号内容（标准输出通常在最后，如 A: [0, 2]）
      content = matches[-1]
      indices = [int(num) for num in re.findall(r'\d+', content)]
      return indices
        
  return []
  # match = re.search(r'\[(.*?)\]', text, re.DOTALL)
    
  # if match:
  #       content = match.group(1)
  #       # 第二步：直接用正则 \d+ 提取里面所有的数字序列，无视任何字母、标点或空格
  #       indices = [int(num) for num in re.findall(r'\d+', content)]
  #       return indices
        
  # return []

def parse(text):
  match = re.search(r'\b(yes|no)\b', text, re.IGNORECASE)
    
  if match:
    extracted_answer = match.group(1).lower()
    return extracted_answer == "yes"
  else:
    return False

def parse1(text):
  valid_indices = []
    
  # 核心正则模式原理解析：
  # \[\s*(\d+)\s*\] : 匹配带有方括号的数字，允许数字前后有空格，并捕获数字 (Group 1)
  # \s*[-:]?\s*     : 容错处理：允许方括号和 Yes/No 之间出现空格、冒号或横线 (例如 "[0]: Yes")
  # (yes|no)        : 匹配 yes 或 no，并捕获 (Group 2)
  # re.IGNORECASE   : 忽略大小写
  pattern = re.compile(r'\[\s*(\d+)\s*\]\s*[-:]?\s*(yes|no)', re.IGNORECASE)
  
  # findall 会返回所有匹配到的元组列表，例如: [('0', 'Yes'), ('1', 'No'), ('2', 'No')]
  matches = pattern.findall(text)
  
  for match in matches:
      idx = int(match[0])
      decision = match[1].lower()
      
      if decision == 'yes':
          valid_indices.append(idx)
      
  return valid_indices

def parse2(text: str) -> dict:
    """
    极简高容错版解析函数。
    默认 LLM 按规范输出，同时对细微的标签变化和缺失做兜底处理。
    """
    # 1. 预处理：去除首尾空白，顺便清理可能残留的 <think> 标签块
    clean_text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()
    
    # 2. 提取 Judgement (支持 Yes/No 忽略大小写)
    judgement = None
    jm_match = re.search(r'Judgement:\s*(Yes|No)', clean_text, re.IGNORECASE)
    if jm_match:
        judgement = (jm_match.group(1).lower() == 'yes')

    # 3. 提取 Explanation 和 Answer
    explanation = ""
    answer = ""
    
    # 优先匹配标准模板：同时抓取 Explanation 和 A:/Answer: 后的内容
    # 使用 re.DOTALL 让 .* 能够跨行匹配
    content_match = re.search(
        r'Explanation:\s*(.*?)\n(?:A|Answer):\s*(.*)', 
        clean_text, 
        re.IGNORECASE | re.DOTALL
    )
    
    if content_match:
        explanation = content_match.group(1).strip()
        answer = content_match.group(2).strip()
    else:
        # 容错兜底：如果没按严格模板输出，直接按行拆分
        lines = [line.strip() for line in clean_text.split('\n') if line.strip()]
        if lines:
            # 默认最后一行一定是最终答案 (自动去除可能附带的 "A: " 标签)
            answer = re.sub(r'^(?:A|Answer):\s*', '', lines[-1], flags=re.IGNORECASE)
            # 前面的所有行归为解释
            explanation = "\n".join(lines[:-1])

    return {
        "judgement": judgement,
        "explanation": explanation,
        "answer": answer
    }



def save_to_jsonl(question, judgement, explanation, answer, cluster_chain_of_entities, file_name,engine):
    # [ToG 最终输出] 每行一条 JSON：answer -> 键 "results"（Freebase 流程中 main_freebase / half_stop 等均调用此函数）
    dict = {"question":question, "judgement":judgement, "explanation":explanation, "results": answer, "reasoning_chains": cluster_chain_of_entities}
    with open("../output/RoCG_{}_{}.jsonl".format(file_name,engine), "a") as outfile:
        json_str = json.dumps(dict)
        outfile.write(json_str + "\n")    

if __name__ == "__main__": 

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
                      default="", help="base LLM model.")
  parser.add_argument("--opeani_api_keys", type=str,
                      default="", help="if the LLM_type is gpt-3.5-turbo or gpt-4, you need add your own openai api keys.")
  parser.add_argument("--num_retain_entity", type=int,
                      default=5, help="Number of entities retained during entities search.")
  parser.add_argument("--prune_tools", type=str,
                      default="llm", help="prune tools for ToG, can be llm (same as LLM_type), bm25 or sentencebert.")
  parser.add_argument("--start",type=int,default=0, help="start from where")
  args = parser.parse_args()

  datas, question_string = prepare_dataset(args.dataset)
  print("Start Running ToG on %s dataset." % args.dataset)
  for i,data in enumerate(tqdm(datas)):
    if i < args.start:
      continue
    question = data[question_string]
    topic_entities = data['topic_entity']
    if len(topic_entities) == 0:
      print("no topic entity, generate without explored paths")
      results = generate_without_explored_paths(question,args)
      # this is really negative
      save_to_jsonl(question,results,"","",[],file_name=args.dataset,engine=args.LLM_type)
      continue 
    print("topic entity found, start retrieving information")
    all_chains = []
    for tid,tnm in topic_entities.items():
      te = Entity(tid,name=tnm)
      print("Constructing Tree")
      tr = Tree(te)
      

      # 更改为锦标赛机制
      for d in range(args.depth):
        tr.expand_next_layer()
        print("start pruning relation depth ", d + 1)
        rel_chain_1 = Tree.get_rel_chains(tr,depth=d + 1)
        print("width: ", len(rel_chain_1))
        
        pr_chain_1 = rel_chain_1.copy()
        temp_chain_1 = []
        while(len(pr_chain_1) > CHUNK):
          print(len(pr_chain_1))
          for i in range(0,len(pr_chain_1),CHUNK):
            chunk_slice = pr_chain_1[i : i + CHUNK]
            result = run_llm(Prompt.pruneRelation(question,CHUNK // 2,chunk_slice),args.temperature_exploration,args.LLM_type)
            candidates = parse0(result)
            for j in candidates:
              if j < len(chunk_slice):
                temp_chain_1.append(chunk_slice[j])
          pr_chain_1 = temp_chain_1.copy()
          temp_chain_1 = [] 
        if len(pr_chain_1) > 0:
          result = run_llm(Prompt.pruneRelation(question,args.width,pr_chain_1),args.temperature_exploration,args.LLM_type)
          candidates = parse0(result)
          candidates_chains = [pr_chain_1[j]  for j in candidates if j < len(pr_chain_1)]

        else:
          candidates_chains = []
        for chain in rel_chain_1:
          if chain not in candidates_chains:
            tr.mask_rel(chain)
          else:
            print("Accept relation ", [c.id for c in chain])

        print("start pruning entity depth :",d + 1)
        entities_1 = Tree.get_entity_by_chain(tr,depth=d + 1)
        pr_pool = []
        for chain,entities in entities_1.items():
          for e in entities:
            pr_pool.append((chain,e))

        SAFE_TOP_K = 3 * CHUNK #300

        if len(pr_pool) > SAFE_TOP_K:
          print(f"Pool size {len(pr_pool)} too large, triggering {args.prune_tools} coarse filter ...")

          pr_pool = prune_pool_hybrid_rrf(question,pr_pool,top_k=SAFE_TOP_K)

        temp_pool = []
        print(f"Global entity pool size: {len(pr_pool)}")
        while(len(pr_pool) > CHUNK):
          
          for i in range(0,len(pr_pool),CHUNK):
            chunk_slice = pr_pool[i:i + CHUNK]

            chunk_dict = {}
            for ch,ent in chunk_slice:
              if ch not in chunk_dict:
                chunk_dict[ch] = []
              chunk_dict[ch].append(ent)

            prompt = Prompt.pruneEntities(question, CHUNK // 2, chunk_dict)
            if prompt:
              local_map = [] 
              for ch,ents in chunk_dict.items():
                for ent in ents:
                  local_map.append((ch,ent))
              result = run_llm(prompt,args.temperature_exploration,args.LLM_type)
              candidates = parse0(result)
              for j in candidates:
                if j < len(local_map):
                  temp_pool.append(local_map[j])

          pr_pool = temp_pool.copy()
          temp_pool = []

        candidates_pairs = []
        if len(pr_pool) > 0:
          final_dict = {}
          for ch,ent in pr_pool:
            if ch not in final_dict:
              final_dict[ch] = [] 
            final_dict[ch].append(ent)

          prompt = Prompt.pruneEntities(question,args.num_retain_entity,final_dict)

          if prompt:
            final_map = []
            for ch,ents in final_dict.items():
              for ent in ents:
                final_map.append((ch,ent))
            result = run_llm(prompt,args.temperature_exploration,args.LLM_type)
            candidates = parse0(result)
            candidates_pairs = [final_map[j] for j in candidates if j < len(final_map)]
              
        else:
          print("Entity pool is empty, no candidates to prune.")

        survivors_set = set(candidates_pairs)
        prune_groups = {}
        for chain, entities in entities_1.items():
            for e in entities:
                if (chain, e) not in survivors_set:
                    if chain not in prune_groups:
                        prune_groups[chain] = set() # 传入 set 类型 id 集合给重写的 mask_ent
                    prune_groups[chain].add(e.id)
                    
        for chain, target_ids in prune_groups.items():
            tr.mask_ents(chain, target_ids)

      chains = Tree.generate_all_chains(tr)
      print("all-chains number:",len(chains))
      all_chains.extend(chains)
    prompt = Prompt.all_chain_reasoning(question,all_chains)
    result = run_llm(prompt,args.temperature_reasoning,args.LLM_type)
    print(result)
    out = parse2(result)
    all_chains_str = [ [j.name if i % 2 == 0 else j.id for i,j in enumerate(chain) ] 
      for chain in all_chains]
    save_to_jsonl(question,out['judgement'],out['explanation'],out['answer'],all_chains_str,args.dataset,args.LLM_type)

    

      

    





  # # print(run_llm("Who are you",0.1,128))
  # print("start")
  # t = Tree(Entity("m.03_dwn"),depth=3)
  # print(len(t.children))
  # print("start getting relation")
  # xs = Tree.get_rel_chains(t,1)
  # for i in xs[1:]:
  #   t.mask_rel(i)
  # print(t.children)
  # print("only left: ", xs[0][0].id)
  # print("start getting entities by chains")
  # its = Tree.get_entity_by_chain(t,depth=1).items()
  # print(len(its))
  # input("here")
  # for k,v in its:
  #   print(k[1].id)
  #   print([v.name for v in v])
  # print(len(Tree.get_rel_chains(t,1)))
  # print(len(Tree.get_rel_chains(t,2)))
  # print(len(Tree.get_rel_chains(t,3)))