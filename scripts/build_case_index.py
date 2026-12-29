#!/usr/bin/env python3
"""Build FAISS indices for LawThinker's Case Retrieval tool (`case_retrieval`).

Expected input JSONL format (`minshi.jsonl` for civil cases, `xingshi.jsonl` for criminal cases):
Each line is a JSON object with two string fields:
    {"case_name": "张三与李四民间借贷纠纷一审民事判决书", "content": "原告张三诉称……本院认为……判决如下……"}

Usage:
  1. Generate a minimal demo corpus & build FAISS indices to verify your environment:
     python scripts/build_case_index.py --create-sample --encoder CSITFun/SAILER_zh

  2. Build indices from your own full civil and criminal JSONL corpora:
     python scripts/build_case_index.py \
         --civil-corpus ./src/data/knowledge/case/minshi.jsonl \
         --criminal-corpus ./src/data/knowledge/case/xingshi.jsonl \
         --output-dir ./src/data/knowledge/case \
         --encoder CSITFun/SAILER_zh
"""
import argparse
import json
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import tools.case_tool as case_tool


SAMPLE_CIVIL_CASES = [
    {
        "case_name": "王某与李某民间借贷纠纷一审民事判决书",
        "content": "原告王某依据借条及银行转账凭证诉请被告李某偿还借款本金10万元及逾期利息。本院认为，合法的借贷关系受法律保护，被告逾期未还款构成违约，依照《中华人民共和国民法典》第六百七十五条、第六百七十六条判决被告偿还本金及利息。",
    },
    {
        "case_name": "张某与某物业服务有限公司物业服务合同纠纷一审民事判决书",
        "content": "原告某物业公司诉请业主张某支付拖欠的物业费。本院认为，物业公司已依约提供公共区域保洁与安保服务，业主不得以未享受个别服务为由拒交物业费，依照《中华人民共和国民法典》第九百四十四条判决支持原告物业费诉请。",
    },
]

SAMPLE_CRIMINAL_CASES = [
    {
        "case_name": "陈某盗窃罪一审刑事判决书",
        "content": "公诉机关指控被告人陈某秘密窃取他人财物共计人民币12000元，数额较大。被告人到案后如实供述并退赔全部赃款取得谅解。本院认为，被告人陈某以非法占有为目的秘密窃取公私财物，构成盗窃罪，依照《中华人民共和国刑法》第二百六十四条、第六十七条第三款判处有期徒刑七个月，并处罚金人民币三千元。",
    },
    {
        "case_name": "刘某危险驾驶罪一审刑事判决书",
        "content": "被告人刘某饮酒后在道路上驾驶机动车，经鉴定血液酒精含量为145mg/100ml，系醉酒驾驶。本院认为，被告人刘某在道路上醉酒驾驶机动车，其行为已构成危险驾驶罪，依照《中华人民共和国刑法》第一百三十三条之一第一款判处拘役二个月，并处罚金人民币四千元。",
    },
]


def write_sample_corpora(output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    civil_path = os.path.join(output_dir, "minshi.jsonl")
    crim_path = os.path.join(output_dir, "xingshi.jsonl")
    if not os.path.exists(civil_path):
        with open(civil_path, "w", encoding="utf-8") as f:
            for item in SAMPLE_CIVIL_CASES:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"Wrote sample civil corpus: {civil_path}")
    if not os.path.exists(crim_path):
        with open(crim_path, "w", encoding="utf-8") as f:
            for item in SAMPLE_CRIMINAL_CASES:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"Wrote sample criminal corpus: {crim_path}")
    return civil_path, crim_path


def main():
    parser = argparse.ArgumentParser(description="Build FAISS civil & criminal case retrieval indices for LawThinker.")
    parser.add_argument("--output-dir", default="./src/data/knowledge/case", help="Directory to store .faiss and .meta.jsonl files")
    parser.add_argument("--civil-corpus", default="./src/data/knowledge/case/minshi.jsonl", help="Path to civil judgments JSONL")
    parser.add_argument("--criminal-corpus", default="./src/data/knowledge/case/xingshi.jsonl", help="Path to criminal judgments JSONL")
    parser.add_argument("--encoder", default=os.environ.get("SAILER_MODEL_PATH", "CSITFun/SAILER_zh"), help="HuggingFace ID or local path to SAILER_zh encoder")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--create-sample", action="store_true", help="Write minimal sample civil/criminal JSONL files if absent")
    args = parser.parse_args()

    if args.create_sample:
        args.civil_corpus, args.criminal_corpus = write_sample_corpora(args.output_dir)

    case_tool.MODEL_PATH = args.encoder
    os.makedirs(args.output_dir, exist_ok=True)

    for label, corpus_p, prefix in [
        ("Civil (minshi)", args.civil_corpus, "minshi"),
        ("Criminal (xingshi)", args.criminal_corpus, "xingshi"),
    ]:
        if not os.path.exists(corpus_p):
            print(f"[Skip] {label} corpus not found at {corpus_p} (pass --create-sample to generate a demo corpus).")
            continue
        index_p = os.path.join(args.output_dir, f"{prefix}.faiss")
        meta_p = os.path.join(args.output_dir, f"{prefix}.meta.jsonl")
        print(f"Building {label} FAISS index from {corpus_p} using encoder {args.encoder}...")
        case_tool.build_and_save_index(corpus_p, index_p, meta_p, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
