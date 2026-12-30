import json
from rag import ask_rag

TEST_QUESTIONS = [
    {
        "id": "Q1",
        "question": "What are the six functions of the NIST CSF 2.0 incident response life cycle model?",
        "expected_source": "NIST.SP.800-61r3.pdf",
    },
    {
        "id": "Q2",
        "question": "What immediate steps should an organization take to remediate a confirmed phishing attack involving malware?",
        "expected_source": "cisa_phishing_guidance.pdf",
    },
    {
        "id": "Q3",
        "question": "Why are SMS-based and push-notification MFA without number matching considered weak against phishing?",
        "expected_source": "cisa_phishing_guidance.pdf",
    },
    {
        "id": "Q4",
        "question": "What controls does BNM RMiT require regarding clickable hyperlinks in SMS messages and customer kill switches?",
        "expected_source": "bnm_rmit_2026.pdf",
    },
    {
        "id": "Q5",
        "question": "What is the maximum unplanned downtime allowed for critical systems under BNM RMiT?",
        "expected_source": "bnm_rmit_2026.pdf",
    },
]


def run_eval():
    results = []
    hits = 0

    for item in TEST_QUESTIONS:
        print(f"\n[{item['id']}] {item['question']}")
        res = ask_rag(item["question"])
        hit = any(item["expected_source"].lower() in s.lower() for s in res["sources"])
        if hit:
            hits += 1

        print(f"  Sources : {res['sources']}  ({'HIT' if hit else 'MISS'})")
        print(f"  Answer  : {res['answer'][:220]}...")
        results.append({
            "id": item["id"],
            "question": item["question"],
            "expected_source": item["expected_source"],
            "actual_sources": res["sources"],
            "source_hit": hit,
            "answer": res["answer"],
        })

    print(f"\n=== Evaluation Complete: {hits}/{len(TEST_QUESTIONS)} source hits ===")
    with open("eval_rag_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Saved full outputs to backend/eval_rag_results.json")


if __name__ == "__main__":
    run_eval()