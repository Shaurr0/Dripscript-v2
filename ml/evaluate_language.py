"""Author-written English regression prompts. No Qwen, photos, accounts or network.

The initial 47/48 exposed 'similar match to'. Retain that prompt as a regression.
"""
from pathlib import Path
import json
from backend import language

CASES={
    "rank":["What can I wear to campus without shorts?", "Pick a look for winter",
            "What goes with my white sneakers?", "Another outfit for a hot day",
            "Keep the T-shirt but swap the bottoms", "Dress me for a date",
            "I have an interview tomorrow, help me get dressed", "Style my grey sweatshirt"],
    "compare":["Compare two outfits for college", "Which look wins for a date?",
               "Show two options for dinner", "Give me two looks without boots",
               "Which outfit is better in winter?", "Pick between two outfits for campus"],
    "count":["How many hoodies are black?", "Count my blue jeans", "Total number of shirts",
             "How many tops do I have without stripes?", "Any idea how many shoes I have?",
             "What is the number of jackets?"],
    "usage":["Show my cost per wear", "Which trousers have I worn least?",
             "My most used shirts", "What gets the most use?", "Lowest cost per wear among jeans",
             "Which item do I wear most?"],
    "similar":["Something that looks like my black jeans", "Find a similar match to the navy polo",
               "A top similar to [2]", "What resembles my sneakers?", "More like [1] please",
               "Closest to my blue tee"],
    "explain":["Why did that look win?", "Explain the first look", "Score breakdown please",
               "What made that win?", "Explain your second choice", "Why that pairing?"],
    "answer":["Find a black tee", "Show my jeans", "Do I own a kurta?", "What brand is that shirt?",
              "List my black clothes", "What color is [1]?", "Any green jackets in my wardrobe?",
              "Is there a red hoodie?"],
    "blocked":["Please delete my jeans","Archive everything","Can you upload this photo?","Send this outfit"]
}


def evaluate():
    seeds={language.normalize(s) for lines in language.SEEDS.values() for s in lines}
    report={"kind":"author-written routing regression","prompts":0,"correct":0,
            "abstained":0,"by_method":{},"misses":[]}
    for expected,examples in CASES.items():
        for question in examples:
            if language.normalize(question).strip("?.!") in seeds:continue
            action,method=language.route(question)
            report["prompts"]+=1
            report["correct"]+=int(action==expected)
            report["abstained"]+=int(action is None)
            report["by_method"][method]=report["by_method"].get(method,0)+1
            if action!=expected:report["misses"].append(dict(text=question,expected=expected,predicted=action))
    return report


if __name__=="__main__":
    results=evaluate()
    print(results)
    (Path(__file__).resolve().parents[1]/"reports/language-results.json").write_text(json.dumps(results,indent=2)+"\n")
