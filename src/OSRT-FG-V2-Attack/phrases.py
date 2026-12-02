"""Exact-span, relation-preserving queries from independent target captions."""
import hashlib
import re

FAMILIES=("full","entity","relation")
PARSER_MODEL="en_core_web_sm"


def canonical(text):
    return " ".join(re.findall(r"[a-z0-9]+",text.lower()))


def load_parser():
    import spacy
    if spacy.__version__!="3.8.7":
        raise RuntimeError("FGV2 requires pinned spaCy3.8.7 inside MoLab")
    try:
        nlp=spacy.load(PARSER_MODEL,disable=["ner"])
    except OSError as error:
        raise RuntimeError("Install pinned en_core_web_sm inside MoLab before running FGV2") from error
    if "parser" not in nlp.pipe_names:
        raise RuntimeError("Dependency parser required; no silent clause-splitting fallback")
    if nlp.meta.get("version")!="3.8.0":
        raise RuntimeError("FGV2 requires pinned en_core_web_sm3.8.0 inside MoLab")
    nlp._research_spacy_version=spacy.__version__
    return nlp


def parser_identity(nlp):
    return {"model":PARSER_MODEL,"model_version":nlp.meta.get("version"),
            "spacy_version":getattr(nlp,"_research_spacy_version",None),
            "pipeline":list(nlp.pipe_names)}


def relation_span(token,doc):
    nodes=list(token.subtree)
    # xcomp/conjoined verbs can inherit their grammatical subject from an ancestor.
    current=token
    visited=set()
    while not any(child.dep_ in ("nsubj","nsubjpass","csubj","csubjpass")
                  for child in current.children):
        if current.i in visited or current.head.i==current.i:
            break
        visited.add(current.i)
        current=current.head
    for child in current.children:
        if child.dep_ in ("nsubj","nsubjpass","csubj","csubjpass"):
            nodes.extend(child.subtree)
    start=min(node.idx for node in nodes)
    end=max(node.idx+len(node.text) for node in nodes)
    return start,end,doc.text[start:end]


def round_robin(rows,caption_count,limit):
    kept=[]
    chosen=set()
    while len(kept)<min(limit,len(rows)):
        before=len(kept)
        for caption_index in range(caption_count):
            for index,row in enumerate(rows):
                if index not in chosen and any(m["caption_index"]==caption_index for m in row["mentions"]):
                    chosen.add(index)
                    kept.append(row)
                    break
            if len(kept)>=limit:
                break
        if len(kept)==before:
            break
    return kept,[row for index,row in enumerate(rows) if index not in chosen]


def extract_queries(captions,nlp,cap_per_family=6):
    if len(captions)!=5:
        raise ValueError("Five independent captions required")
    by_family={name:{} for name in FAMILIES}
    def add(family,text,index,start,end):
        if not canonical(text):
            return
        key=canonical(text)
        mention={"caption_index":index,"start":start,"end":end,"text":text}
        if captions[index][start:end]!=text:
            raise ValueError("Query provenance span mismatch")
        if key in by_family[family]:
            if mention not in by_family[family][key]["mentions"]:
                by_family[family][key]["mentions"].append(mention)
            return
        by_family[family][key]={"query_id":family+"_"+hashlib.sha256(key.encode()).hexdigest()[:12],
                               "family":family,"text":text,"canonical":key,"mentions":[mention]}
    for index,caption in enumerate(captions):
        start=len(caption)-len(caption.lstrip())
        end=len(caption.rstrip())
        add("full",caption[start:end],index,start,end)
        doc=nlp(caption)
        for chunk in doc.noun_chunks:
            add("entity",chunk.text,index,chunk.start_char,chunk.end_char)
        for token in doc:
            if token.pos_=="VERB" and token.dep_ not in ("aux","auxpass"):
                begin,end,text=relation_span(token,doc)
                add("relation",text,index,begin,end)
    counts={family:len(rows) for family,rows in by_family.items()}
    active=[family for family in FAMILIES if by_family[family]]
    queries=[]
    omitted=[]
    for family in active:
        rows=list(by_family[family].values())
        kept,unused=round_robin(rows,len(captions),cap_per_family)
        omitted.extend(unused)
        for row in kept:
            queries.append({**row,"base_weight":1/(len(active)*len(kept))})
    if not queries:
        raise ValueError("No target queries")
    return queries,{"parser":parser_identity(nlp),"active_families":active,
                    "raw_unique_counts":counts,"selected_counts":{
                        family:sum(row["family"]==family for row in queries) for family in FAMILIES},
                    "cap_per_family":cap_per_family,"omitted_queries":omitted,
                    "fallback_full_only":active==["full"],
                    "selection":"round-robin across caption provenance within each family",
                    "deduplication":"canonical within family across captions; full/relation overlap retained"}
