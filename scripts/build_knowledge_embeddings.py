#!/usr/bin/env python3
"""Build BGE-M3 dense embedding files (.npy) for LawThinker's statute and criminal charge knowledge bases.

Generates:
  - src/data/knowledge/law/law_encodings.npy       (55,348 statute full texts)
  - src/data/knowledge/law/law_name_encodings.npy  (55,348 statute titles/article IDs)
  - src/data/knowledge/crime/crime_encodings.npy   (513 chapter-grouped charges for expansion)
  - src/data/knowledge/check/crime_encodings.npy   (346 standardized charges for consistency checking)
"""
import argparse
import json
import os
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Encode LawThinker statute & charge knowledge bases with BGE-M3.")
    parser.add_argument("--bge-model", default=os.environ.get("BGE_MODEL_PATH", "BAAI/bge-m3"), help="HuggingFace model ID or local path to BAAI/bge-m3")
    parser.add_argument("--knowledge-dir", default="./src/data/knowledge", help="Path to src/data/knowledge directory")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer
    print(f"Loading embedding model: {args.bge_model}")
    bge = SentenceTransformer(args.bge_model)

    # 1. Statute embeddings (55,348 provisions across 1,258 titles)
    law_json_path = os.path.join(args.knowledge_dir, "law", "law.json")
    with open(law_json_path, "r", encoding="utf-8") as f:
        law_repo = json.load(f)
    law_names = list(law_repo.keys())
    law_full_texts = [f"{k}:{v}" for k, v in law_repo.items()]

    print(f"Encoding {len(law_names)} statute titles...")
    name_emb = bge.encode(law_names, batch_size=args.batch_size, show_progress_bar=True, normalize_embeddings=True)
    np.save(os.path.join(args.knowledge_dir, "law", "law_name_encodings.npy"), name_emb.astype(np.float32))

    print(f"Encoding {len(law_full_texts)} statute provisions...")
    law_emb = bge.encode(law_full_texts, batch_size=args.batch_size, show_progress_bar=True, normalize_embeddings=True)
    np.save(os.path.join(args.knowledge_dir, "law", "law_encodings.npy"), law_emb.astype(np.float32))

    # 2. Charge expansion embeddings (513 chapter-grouped entries)
    crime_exp_path = os.path.join(args.knowledge_dir, "crime", "crime_list")
    with open(crime_exp_path, "r", encoding="utf-8") as f:
        crime_chapters = json.load(f)
    exp_names = [c for ch in crime_chapters for c in ch]
    print(f"Encoding {len(exp_names)} chapter-grouped charges for charge_expansion...")
    exp_emb = bge.encode(exp_names, batch_size=args.batch_size, show_progress_bar=True, normalize_embeddings=True)
    np.save(os.path.join(args.knowledge_dir, "crime", "crime_encodings.npy"), exp_emb.astype(np.float32))

    # 3. Charge-law consistency check embeddings (346 standardized charges)
    crime_chk_path = os.path.join(args.knowledge_dir, "check", "crime_list.json")
    with open(crime_chk_path, "r", encoding="utf-8") as f:
        chk_names = json.load(f)
    print(f"Encoding {len(chk_names)} standardized charges for crime_law_consistency_check...")
    chk_emb = bge.encode(chk_names, batch_size=args.batch_size, show_progress_bar=True, normalize_embeddings=True)
    np.save(os.path.join(args.knowledge_dir, "check", "crime_encodings.npy"), chk_emb.astype(np.float32))

    print("All knowledge base embeddings generated successfully.")


if __name__ == "__main__":
    main()
