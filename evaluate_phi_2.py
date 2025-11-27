#!/usr/bin/env python3
"""
evaluate_llm.py

Sends prompts to a locally hosted LM Studio model (phi-2) and computes BLEU & ROUGE scores.
"""

import requests
import nltk
import evaluate

# download NLTK data the first time
nltk.download("punkt", quiet=True)

def main():
    # 1. Define your test set
    prompts = [
        "Translate to French: How are you?",
        "Summarize: The quick brown fox jumps over the lazy dog."
    ]

    # If you have ground-truths (for translation, summarization, etc.)
    references = [
        ["Comment ça va?"],
        ["A fox leaps over a lazy dog."]
    ]

    # 2. Hit your LM Studio endpoint for each prompt
    endpoint = "http://localhost:1234/v1/chat/completions"
    predictions = []
    for prompt in prompts:
        payload = {
            "model": "phi-2",
            "messages": [{"role": "user", "content": prompt}]
        }
        response = requests.post(endpoint, json=payload)
        response.raise_for_status()

        data = response.json()
        # Adjust if your server’s response structure differs
        text = data["choices"][0]["message"]["content"].strip()
        predictions.append(text)

    # 3. Load the metric(s) you need
    bleu = evaluate.load("bleu")
    rouge = evaluate.load("rouge")
    sacre = evaluate.load("sacrebleu")
    meteor_metric = evaluate.load("meteor")
    chrf_metric  = evaluate.load("chrf")
    bertscore    = evaluate.load("bertscore")
    bleurt_metric= evaluate.load("bleurt")



    # 4. Compute scores
    bleu_score = bleu.compute(predictions=predictions, references=references)["bleu"]
    rouge_scores = rouge.compute(predictions=predictions, references=references)
    meteor_res = meteor_metric.compute(predictions=predictions, references=references)
    chrf_res   = chrf_metric.compute(predictions=predictions, references=references)
    bert_res   = bertscore.compute(
        predictions=predictions, 
        references=references, 
        lang="en"
    )



    # 5. Print results
    print(f"METEOR:    {meteor_res['meteor']:.4f}")
    print(f"ChrF:      {chrf_res['score']:.4f}")
    print("BERTScore:", {k: round(v.mean().item(),4) for k,v in bert_res.items()})
    print(f"Predictions: {predictions}\n")
    print(f"BLEU Score: {bleu_score:.4f}")
    print("ROUGE Scores:")
    for key, value in rouge_scores.items():
        print(f"  {key}: {value:.4f}")

if __name__ == "__main__":
    main()