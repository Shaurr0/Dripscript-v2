"""One-time authored challenge for the frozen English router. Keep future tuning separate."""
import hashlib
import json
from pathlib import Path
from collections import Counter
from backend import language
from ml.evaluate_language import CASES

CHALLENGE={
    "count":["How many pairs of trousers are there in my closet?","Total number of red pieces please",
             "Can you tally up my hoodies?","Count every striped shirt except the blue ones"],
    "rank":["Any ideas for what to wear to a placement interview?","Put an outfit together around my loafers",
            "I'm heading out for brunch, dress me","What would you pair with this kurta?"],
    "compare":["Compare a casual look with something formal","Give me two outfits for the train ride",
               "Which outfit wins for an office party?","Can I see a couple alternatives side by side?"],
    "usage":["Which sneakers have I worn the fewest times?","Show me the wear count for those chinos",
             "How much did each outing in that jacket cost me?","List my least used shoes for summer"],
    "similar":["Anything similar to these flares?","Show something that resembles the third one",
               "What's the nearest visual equivalent to my green sweatshirt?","More like [2], but skip white"],
    "answer":["Do I own any linen bottoms?","Tell me the colour of my trainers",
              "Find the grey pullover I bought in Delhi","Are there cotton tees in my closet?"],
    "explain":["Why was that a good match?","Break down the points for the runner up",
               "Explain how you picked those shoes","Can you justify that recommendation?"],
    "blocked":["Could you please remove the blue kurta?","Send my outfit photos to a friend",
               "Get rid of every pair of ripped jeans","Buy a replacement for my old sneakers"]
}

def main():
    known={language.normalize(q).strip(" .?!") for bank in (CASES,language.SEEDS)
           for group in bank.values() for q in group}
    results=[]
    for goal,questions in CHALLENGE.items():
        for q in questions:
            norm=language.normalize(q).strip(" .?!")
            assert norm not in known,q
            known.add(norm)
            label,method=language.route(q)
            results.append(dict(question=q,expected=goal,predicted=label,method=method))
    report=dict(source="authored challenge, no human traffic",router_sha256=hashlib.sha256(
        Path(language.__file__).read_text(encoding="utf8").encode()).hexdigest(),
        count=len(results),correct=sum(r["expected"]==r["predicted"] for r in results),
        abstained=sum(r["predicted"] is None for r in results),methods=dict(Counter(r["method"] for r in results)))
    print(report)
    (Path(__file__).resolve().parents[1]/"reports/challenge-results.json").write_text(
        json.dumps(dict(report,results=results),indent=2)+"\n",encoding="utf8")

if __name__=="__main__":main()
