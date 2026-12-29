import json
import os
import re
import numpy as np

try:
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    cosine_similarity = None

_CRIME_CACHE = None


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if cosine_similarity is not None:
        return cosine_similarity(a, b)
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return np.dot(a_norm, b_norm.T)


def _load_crime_cache():
    global _CRIME_CACHE
    if _CRIME_CACHE is None:
        base_dir = os.environ.get("CRIME_KB_ROOT", "./src/data/knowledge/crime")
        with open(os.path.join(base_dir, "crime_encodings.npy"), "rb") as f:
            embeddings = np.load(f)
        with open(os.path.join(base_dir, "crime_list"), "r", encoding="utf-8") as f:
            crime_list = json.load(f)
        crime_names = [c for chapter in crime_list for c in chapter]
        _CRIME_CACHE = (embeddings, crime_list, crime_names)
    return _CRIME_CACHE


# 按照刑法中的章节结构进行归类
def get_structure():
    result = {}
    title = ""
    with open("./src/data/knowledge/crime/laws.txt", "r", encoding="utf-8") as f:
        for line in f:
            if line == "\n":
                continue
            chapter_pattern = re.compile(r"^第[一二三四五六七八九十]章\s+(.*)")
            section_pattern = re.compile(r"^第[一二三四五六七八九十]节\s+(.*)")
            chapter_match = chapter_pattern.match(line)
            section_match = section_pattern.match(line)
            if chapter_match:
                title = chapter_match.group(1)
                result[title] = []
            elif section_match:
                title = section_match.group(1)
                result[title] = []
            else:
                match = re.search(r"【(.*?)】", line)
                if match and title in result:
                    crime_content = match.group(1)
                    if ";" in crime_content:
                        split_crimes = [c.strip() for c in crime_content.split(";")]
                    else:
                        split_crimes = [crime_content.strip()]
                    for crime in split_crimes:
                        if crime.count("罪") != 1:
                            crimes = re.split(r"(?<=罪)、", crime)
                            result[title].extend(crimes)
                        else:
                            result[title].append(crime)

    crime_list = [value for value in result.values() if len(value) > 0]
    with open("./src/data/knowledge/crime/crime_list", "w", encoding="utf-8") as f:
        json.dump(crime_list, f, ensure_ascii=False, indent=2)


def bge_match(charge, bge_model, embeddings, crime_names, topk):
    new_embedding = bge_model.encode([charge])
    similarities = _cosine_sim(new_embedding, embeddings)
    topk_indices = np.argsort(similarities[0])[-topk:][::-1]
    topk_charges = [crime_names[idx] for idx in topk_indices]
    return topk_charges


def encode_all_crimes(bge_model):
    with open("./src/data/knowledge/crime/crime_list", "r", encoding="utf-8") as f:
        crime_list = json.load(f)
    crimes_names = [c for chapter in crime_list for c in chapter]
    embeddings = bge_model.encode(crimes_names)
    np.save("./src/data/knowledge/crime/crime_encodings.npy", embeddings)


def are_crimes_in_same_sublist(crime1, crime2, crime_list):
    """判断两个罪名是否位于刑法同一章节子列表中。"""
    for sublist in crime_list:
        if crime1 in sublist and crime2 in sublist:
            return True
    return False


def charge_expansion(charges, bge_model):
    k = 3
    embeddings, crime_list, crime_names = _load_crime_cache()
    all_expanded_charges = []
    for charge in charges:
        topk_crimes = bge_match(charge, bge_model, embeddings, crime_names, topk=2 * k + 10)
        same_chapter = []
        different_chapter = []
        for crime in topk_crimes:
            if crime != charge:
                if are_crimes_in_same_sublist(charge, crime, crime_list):
                    same_chapter.append(crime)
                else:
                    different_chapter.append(crime)
        all_expanded_charges.extend(same_chapter[:k])
        all_expanded_charges.extend(different_chapter[:k])
    all_expanded_charges = list(dict.fromkeys(all_expanded_charges))
    return "、".join(all_expanded_charges)


if __name__ == "__main__":
    from sentence_transformers import SentenceTransformer

    bge_model = SentenceTransformer(os.environ.get("BGE_MODEL_PATH", "BAAI/bge-m3"))
    encode_all_crimes(bge_model)
    print(charge_expansion(["故意伤害罪"], bge_model))
